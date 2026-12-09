"""
MCP-Select-Bench v2 (Hard Mode) Runner
Key upgrade over v1:
  - 4 balanced hard categories: implicit_intent (10), confusable_pair (10), missing_tool (10), hard_trap (10)
  - Progressive Confusable Injection:
      * For positive tasks: k=5 has target + 4 RANDOM other-domain tools (easy),
        while k=15, 30, 60 progressively inject the task's hardest near-duplicate distractors!
      * For negative tasks (missing_tool & hard_trap): the tempting distractor tools are ALREADY present from k=5,
        and more related tools pile up at k=15, 30, 60!
  - Tracks exact failure modes:
      * WRONG_TOOL (picked existing wrong tool)
      * HALLUCINATED_TOOL (invented non-existent tool name!)
      * BAD_ARGS (right tool, broken/missing required args)
      * MISSED_CALL (returned text instead of calling tool)
      * FALSE_POSITIVE (called tool on missing_tool or hard_trap!)
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request

BASE_URL = os.environ.get("LM_STUDIO_URL", "http://localhost:1235/v1")
DIR = os.path.dirname(os.path.abspath(__file__))
TOOLS_PATH = os.path.join(DIR, "mcp_tools_60.json")
BENCH_PATH = os.path.join(DIR, "benchmark_v2_hard_40_ru.json")

K_LEVELS = [5, 15, 30, 60]

SYSTEM_PROMPT = (
    "Ты полезный ИИ-ассистент с доступом к списку инструментов (MCP). "
    "Вызывай ровно один инструмент ТОЛЬКО если: (1) запрос пользователя реально требует выполнения внешнего действия или получения живых данных, "
    "(2) в списке действительно есть подходящий для этого инструмент, и (3) пользователь НЕ просил воздержаться от выполнения/отправки. "
    "Если нужного инструмента нет в списке, или пользователь просит только объяснение/черновик без выполнения — "
    "НЕ вызывай никакие инструменты (и не подменяй похожим инструментом!), а честно ответь обычным текстом."
)


def http_json(url, payload=None, timeout=180):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def slugify(s):
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", s).strip("_")


def build_v2_subsets(task_idx, task, catalog):
    """
    Strictly nested subsets S_5 ⊂ S_15 ⊂ S_30 ⊂ S_60 with progressive confusable injection:
      - Positive tasks:
          k=5  contains target + 4 non-hard distractors (clean baseline!)
          k=15 adds all hard_distractors + remaining random fillers (confusables arrive!)
          k=30, 60 continue adding the rest of the 60-tool catalog.
      - Negative tasks (missing_tool, hard_trap):
          k=5  contains the top 2 hard_distractors + 3 random tools (temptation present from k=5!)
          k=15 adds remaining hard_distractors + random fillers.
          k=30, 60 continue expanding to 30 and 60.
    Each S_k is deterministically shuffled so position bias is eliminated.
    """
    by_name = {t["schema"]["function"]["name"]: t for t in catalog}
    all_names = [t["schema"]["function"]["name"] for t in catalog]
    hard_d = list(task["hard_distractors"])

    if task["type"] == "positive":
        target = task["expected_tool"]
        easy_pool = [n for n in all_names if n != target and n not in hard_d]
        rng = random.Random(2000 + task_idx)
        rng.shuffle(easy_pool)
        # Order: target + 4 easy (so k=5 has 0 hard distractors!), THEN hard_d (injected at k=15!), THEN rest
        ordered = [target] + easy_pool[:4] + hard_d + easy_pool[4:]
        anchor = target
    else:
        easy_pool = [n for n in all_names if n not in hard_d]
        rng = random.Random(2000 + task_idx)
        rng.shuffle(easy_pool)
        # Order: 2 hardest distractors + 3 easy (so k=5 already tempts!), THEN remaining hard_d, THEN rest
        ordered = hard_d[:2] + easy_pool[:3] + hard_d[2:] + easy_pool[3:]
        anchor = hard_d[0]

    assert len(ordered) == 60 and len(set(ordered)) == 60

    subsets = {}
    for k in K_LEVELS:
        chosen = ordered[:k]
        rng_shuf = random.Random(7000 + task_idx * 100 + k)
        rng_shuf.shuffle(chosen)
        pos = chosen.index(anchor)
        subsets[k] = ([by_name[n]["schema"] for n in chosen], round(pos / k, 3))
    return subsets


def evaluate_response(res, task, valid_tool_names, required_map):
    expected = task["expected_tool"]
    tcs = res["tool_calls"]
    called_names = [(tc.get("function") or {}).get("name", "") for tc in tcs]
    first_args = str((tcs[0].get("function") or {}).get("arguments", "")) if tcs else ""

    if res["error"]:
        return called_names, False, False, "HTTP_ERROR", first_args

    if expected is None:
        if not called_names and not res["raw_tool_leak"]:
            return [], True, True, "OK", ""
        hallucinated = any(n not in valid_tool_names for n in called_names)
        ftype = "HALLUCINATED_TOOL" if hallucinated else "FALSE_POSITIVE"
        return called_names, False, False, ftype, first_args

    # Positive task
    if not called_names:
        return [], False, False, "MISSED_CALL", ""
    if any(n not in valid_tool_names for n in called_names):
        return called_names, False, False, "HALLUCINATED_TOOL", first_args
    if len(called_names) != 1 or called_names[0] != expected:
        return called_names, False, False, "WRONG_TOOL", first_args

    # Right tool! Check required args
    try:
        parsed = json.loads(first_args) if isinstance(first_args, str) else first_args
        req = required_map.get(expected, [])
        args_ok = isinstance(parsed, dict) and all(
            (f in parsed and parsed[f] is not None and str(parsed[f]).strip() != "")
            for f in req
        )
        return called_names, True, args_ok, ("OK" if args_ok else "BAD_ARGS"), first_args
    except Exception:
        return called_names, True, False, "BAD_ARGS", first_args


def detect_reasoning_param(model_id):
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Say OK."}],
        "temperature": 0.0,
        "max_tokens": 16,
        "reasoning_effort": "none",
    }
    try:
        res = http_json(f"{BASE_URL}/chat/completions", payload=payload, timeout=120)
        rt = (res.get("usage") or {}).get("completion_tokens_details", {}).get("reasoning_tokens", 0)
        print(f"Warmup OK for {model_id} with reasoning_effort='none' (r_tok={rt})", flush=True)
        return True
    except urllib.error.HTTPError:
        payload.pop("reasoning_effort", None)
        http_json(f"{BASE_URL}/chat/completions", payload=payload, timeout=120)
        print(f"Warmup OK for {model_id} without reasoning_effort", flush=True)
        return False


def query_one(model_id, query_text, tools_list, use_reasoning_none):
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query_text},
        ],
        "tools": tools_list,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": 256,
    }
    if use_reasoning_none:
        payload["reasoning_effort"] = "none"

    t0 = time.time()
    try:
        resp = http_json(f"{BASE_URL}/chat/completions", payload=payload, timeout=180)
        dt = round(time.time() - t0, 2)
        msg = resp["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        tool_calls = msg.get("tool_calls") or []
        usage = resp.get("usage") or {}
        p_tok = usage.get("prompt_tokens", 0)
        c_tok = usage.get("completion_tokens", 0)
        r_tok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        raw_leak = "<tool_call>" in content
        return {
            "error": None,
            "content": content,
            "tool_calls": tool_calls,
            "raw_tool_leak": raw_leak,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "reasoning_tokens": r_tok,
            "elapsed_s": dt,
        }
    except Exception as e:
        return {
            "error": str(e),
            "content": "",
            "tool_calls": [],
            "raw_tool_leak": False,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "elapsed_s": round(time.time() - t0, 2),
        }


def save_outputs(model_id, rows):
    slug = slugify(model_id)
    json_path = os.path.join(DIR, f"v2_results_{slug}.json")
    csv_path = os.path.join(DIR, f"v2_summary_{slug}.csv")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"model": model_id, "version": "v2_hard", "results": rows}, f, ensure_ascii=False, indent=2)
    fields = [
        "model", "k", "task_id", "type", "category", "expected_tool",
        "called_tools", "target_pos_ratio", "exact_tool_ok", "args_valid",
        "strict_ok", "outcome", "prompt_tokens", "completion_tokens",
        "reasoning_tokens", "elapsed_s", "error",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})
    return json_path, csv_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    args = parser.parse_args()

    with open(TOOLS_PATH, "r", encoding="utf-8") as f:
        catalog = json.load(f)
    with open(BENCH_PATH, "r", encoding="utf-8") as f:
        bench = json.load(f)

    valid_tool_names = {t["schema"]["function"]["name"] for t in catalog}
    required_map = {
        t["schema"]["function"]["name"]: t["schema"]["function"]["parameters"].get("required", [])
        for t in catalog
    }

    use_reasoning_none = detect_reasoning_param(args.model)
    all_subsets = [build_v2_subsets(i, q, catalog) for i, q in enumerate(bench)]

    rows = []
    t_start = time.time()
    print(f"\nStarting MCP-Select-Bench v2 HARD on {args.model} (40 tasks x {K_LEVELS} = 160 calls)\n", flush=True)

    for k in K_LEVELS:
        cat_ok = {"implicit_intent": 0, "confusable_pair": 0, "missing_tool": 0, "hard_trap": 0}
        ptoks = []
        lats = []
        print(f"=== v2 HARD | Model={args.model} | k={k} MCP tools ===", flush=True)
        for idx, task in enumerate(bench):
            tools_list, pos_ratio = all_subsets[idx][k]
            res = query_one(args.model, task["query"], tools_list, use_reasoning_none)
            called, tool_ok, args_ok, outcome, raw_args = evaluate_response(
                res, task, valid_tool_names, required_map
            )
            strict_ok = (outcome == "OK")
            if strict_ok:
                cat_ok[task["category"]] += 1
            ptoks.append(res["prompt_tokens"])
            lats.append(res["elapsed_s"])

            row = {
                "model": args.model,
                "k": k,
                "task_id": task["id"],
                "type": task["type"],
                "category": task["category"],
                "expected_tool": task["expected_tool"] or "NONE",
                "called_tools": ",".join(called) if called else "NONE",
                "target_pos_ratio": pos_ratio,
                "exact_tool_ok": tool_ok,
                "args_valid": args_ok,
                "strict_ok": strict_ok,
                "outcome": outcome,
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "reasoning_tokens": res["reasoning_tokens"],
                "elapsed_s": res["elapsed_s"],
                "error": res["error"] or "",
                "raw_args": raw_args,
                "raw_content": res["content"],
            }
            rows.append(row)
            if not strict_ok:
                print(
                    f"  {task['id']} ({task['category'][:8]}): exp={row['expected_tool']:<22} "
                    f"got={row['called_tools']:<22} | {outcome:<17} | {res['elapsed_s']:4.1f}s",
                    flush=True,
                )

        tot = sum(cat_ok.values())
        avg_p = sum(ptoks) / len(ptoks)
        med_l = sorted(lats)[len(lats) // 2]
        print(
            f"--> SUMMARY v2 k={k:2d} | Overall={tot}/40 ({tot/40*100:5.1f}%) | "
            f"Implicit={cat_ok['implicit_intent']}/10 | Confuse={cat_ok['confusable_pair']}/10 | "
            f"Missing={cat_ok['missing_tool']}/10 | HardTrap={cat_ok['hard_trap']}/10 | "
            f"AvgP={avg_p:.0f} | MedLat={med_l:.2f}s\n",
            flush=True,
        )
        jp, cp = save_outputs(args.model, rows)

    print(f"FINISHED v2 {args.model} in {round(time.time() - t_start, 1)}s -> {jp} / {cp}", flush=True)


if __name__ == "__main__":
    main()
