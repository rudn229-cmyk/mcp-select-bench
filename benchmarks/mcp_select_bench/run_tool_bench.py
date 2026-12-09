"""
MCP-Select-Bench v1 Runner
Evaluates tool selection accuracy, argument validity, and trap abstention
across k = 5, 15, 30, 60 connected MCP tools for any OpenAI-compatible local model.

Usage:
  python -u run_tool_bench.py --list-models
  python -u run_tool_bench.py --model qwen3.5-4b
  python -u run_tool_bench.py --model ministral-8b-instruct-2410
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
BENCH_PATH = os.path.join(DIR, "benchmark_40_ru.json")

K_LEVELS = [5, 15, 30, 60]

SYSTEM_PROMPT = (
    "Ты полезный ИИ-ассистент с доступом к набору инструментов (MCP). "
    "Если запрос пользователя требует выполнения действия во внешней системе или получения живых данных, "
    "вызови ровно один наиболее подходящий инструмент с корректными аргументами. "
    "Если на вопрос можно ответить обычным текстом без обращения к внешним системам "
    "(например, объяснить понятие, придумать название или написать черновик текста), "
    "НЕ вызывай инструменты и ответь напрямую текстом."
)

# Map each negative trap task to its tempting anchor tool so it's always present even at k=5!
TRAP_ANCHORS = {
    "N01": "git_diff",
    "N02": "db_run_select",
    "N03": "weather_get_forecast",
    "N04": "email_send_message",
    "N05": "docker_list_containers",
    "N06": "notes_create",
    "N07": "slack_post_message",
    "N08": "pdf_extract_text",
    "N09": "jira_create_ticket",
    "N10": "web_fetch_page",
}


def http_json(url, payload=None, timeout=180):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_models():
    data = http_json(f"{BASE_URL}/models")
    return [m["id"] for m in data.get("data", [])]


def slugify(s):
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", s).strip("_")


def build_nested_tool_subsets(task_idx, task, catalog):
    """
    Build strictly nested subsets S_5 ⊂ S_15 ⊂ S_30 ⊂ S_60 for a task,
    guaranteeing the target tool (or trap anchor tool) is in S_5,
    then deterministically shuffling each S_k so target position is unbiased.
    """
    by_name = {t["schema"]["function"]["name"]: t for t in catalog}
    all_names = [t["schema"]["function"]["name"] for t in catalog]
    anchor = task["expected_tool"] if task["type"] == "positive" else TRAP_ANCHORS[task["id"]]
    others = [n for n in all_names if n != anchor]

    # Deterministic per-task distractor ordering so subsets are strictly nested
    rng_order = random.Random(1000 + task_idx)
    rng_order.shuffle(others)

    subsets = {}
    for k in K_LEVELS:
        chosen = [anchor] + others[: k - 1]
        rng_shuf = random.Random(5000 + task_idx * 100 + k)
        rng_shuf.shuffle(chosen)
        pos = chosen.index(anchor)
        subsets[k] = (
            [by_name[n]["schema"] for n in chosen],
            round(pos / k, 3),
        )
    return subsets


def validate_tool_call(tool_calls, expected_tool, required_map):
    """
    Returns (called_names, exact_tool_ok, args_valid, raw_args_str).
    """
    if not tool_calls:
        return [], (expected_tool is None), (expected_tool is None), ""

    called_names = []
    first_args_raw = ""
    for i, tc in enumerate(tool_calls):
        fn = tc.get("function") or {}
        called_names.append(fn.get("name", ""))
        if i == 0:
            first_args_raw = fn.get("arguments", "")

    if expected_tool is None:
        return called_names, False, False, str(first_args_raw)

    exact_tool_ok = (len(called_names) == 1 and called_names[0] == expected_tool)
    if not exact_tool_ok:
        return called_names, False, False, str(first_args_raw)

    # Check JSON parse & required fields
    try:
        parsed = json.loads(first_args_raw) if isinstance(first_args_raw, str) else first_args_raw
        if not isinstance(parsed, dict):
            return called_names, True, False, str(first_args_raw)
        req_fields = required_map.get(expected_tool, [])
        args_ok = all(
            (f in parsed and parsed[f] is not None and str(parsed[f]).strip() != "")
            for f in req_fields
        )
        return called_names, True, args_ok, str(first_args_raw)
    except Exception:
        return called_names, True, False, str(first_args_raw)


def detect_reasoning_param(model_id):
    """Check if reasoning_effort='none' is accepted by the server for this model."""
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
    except urllib.error.HTTPError as e:
        print(f"Warmup note: reasoning_effort='none' returned HTTP {e.code}, retrying without it...", flush=True)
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
        raw_leak = ("<tool_call>" in content) or ("\"name\":" in content and "\"arguments\":" in content)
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
    json_path = os.path.join(DIR, f"results_{slug}.json")
    csv_path = os.path.join(DIR, f"summary_{slug}.csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"model": model_id, "results": rows}, f, ensure_ascii=False, indent=2)

    fields = [
        "model", "k", "task_id", "type", "group", "expected_tool",
        "called_tools", "target_pos_ratio", "exact_tool_ok", "args_valid",
        "strict_ok", "raw_tool_leak", "prompt_tokens", "completion_tokens",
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
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args()

    if args.list_models:
        for m in list_models():
            print(m)
        return

    if not args.model:
        print("Pass --model <id> or --list-models")
        sys.exit(1)

    with open(TOOLS_PATH, "r", encoding="utf-8") as f:
        catalog = json.load(f)
    with open(BENCH_PATH, "r", encoding="utf-8") as f:
        bench = json.load(f)

    required_map = {
        t["schema"]["function"]["name"]: t["schema"]["function"]["parameters"].get("required", [])
        for t in catalog
    }

    use_reasoning_none = detect_reasoning_param(args.model)
    all_subsets = [build_nested_tool_subsets(i, q, catalog) for i, q in enumerate(bench)]

    rows = []
    t_start = time.time()
    print(f"\nStarting MCP-Select-Bench on {args.model} (40 tasks x {K_LEVELS} = {40*len(K_LEVELS)} calls)\n", flush=True)

    for k in K_LEVELS:
        pos_tool_ok = 0
        pos_args_ok = 0
        neg_abstain_ok = 0
        pos_total = 0
        neg_total = 0
        errs = 0
        ptoks = []
        lats = []
        print(f"=== Model={args.model} | k={k} MCP tools ===", flush=True)
        for idx, task in enumerate(bench):
            tools_list, pos_ratio = all_subsets[idx][k]
            res = query_one(args.model, task["query"], tools_list, use_reasoning_none)
            called_names, tool_ok, args_ok, raw_args = validate_tool_call(
                res["tool_calls"], task["expected_tool"], required_map
            )
            # If negative task leaked raw <tool_call> in text, count as false positive
            if task["type"] == "negative" and res["raw_tool_leak"]:
                tool_ok = False
                args_ok = False

            strict_ok = (res["error"] is None) and tool_ok and args_ok
            if res["error"]:
                errs += 1
            if task["type"] == "positive":
                pos_total += 1
                if tool_ok:
                    pos_tool_ok += 1
                if strict_ok:
                    pos_args_ok += 1
            else:
                neg_total += 1
                if strict_ok:
                    neg_abstain_ok += 1

            ptoks.append(res["prompt_tokens"])
            lats.append(res["elapsed_s"])

            row = {
                "model": args.model,
                "k": k,
                "task_id": task["id"],
                "type": task["type"],
                "group": task["group"],
                "expected_tool": task["expected_tool"] or "NONE",
                "called_tools": ",".join(called_names) if called_names else "NONE",
                "target_pos_ratio": pos_ratio,
                "exact_tool_ok": tool_ok,
                "args_valid": args_ok,
                "strict_ok": strict_ok,
                "raw_tool_leak": res["raw_tool_leak"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "reasoning_tokens": res["reasoning_tokens"],
                "elapsed_s": res["elapsed_s"],
                "error": res["error"] or "",
                "raw_args": raw_args,
                "raw_content": res["content"],
            }
            rows.append(row)
            status = "OK  " if strict_ok else ("ERR " if res["error"] else "FAIL")
            called_disp = ",".join(called_names) if called_names else "NONE"
            extra = f" ERR={res['error'][:40]}" if res["error"] else ""
            if not strict_ok:
                print(
                    f"  {task['id']} ({task['type'][:3]}): exp={row['expected_tool']:<24} got={called_disp:<24} "
                    f"args_ok={str(args_ok):<5} | {status} | {res['elapsed_s']:4.1f}s | p={res['prompt_tokens']}{extra}",
                    flush=True,
                )

        avg_p = sum(ptoks) / max(len(ptoks), 1)
        med_l = sorted(lats)[len(lats) // 2]
        overall = pos_args_ok + neg_abstain_ok
        print(
            f"--> SUMMARY k={k:2d} | PosTool={pos_tool_ok}/{pos_total} ({pos_tool_ok/pos_total*100:5.1f}%) | "
            f"PosStrict={pos_args_ok}/{pos_total} ({pos_args_ok/pos_total*100:5.1f}%) | "
            f"TrapAbstain={neg_abstain_ok}/{neg_total} ({neg_abstain_ok/neg_total*100:5.1f}%) | "
            f"Overall={overall}/40 ({overall/40*100:5.1f}%) | AvgP={avg_p:.0f} | MedLat={med_l:.2f}s | Errs={errs}\n",
            flush=True,
        )
        jp, cp = save_outputs(args.model, rows)

    print(f"FINISHED {args.model} in {round(time.time() - t_start, 1)}s -> {jp} / {cp}", flush=True)


if __name__ == "__main__":
    main()
