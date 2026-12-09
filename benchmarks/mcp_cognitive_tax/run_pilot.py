"""
Pilot Study: The Cognitive Tax of MCP Tools on Compact LLMs (v1)
Factorial Design:
  - 30 fresh Russian problems (10 arithmetic, 10 percent/rate, 10 logic/trap)
  - 3 MCP tool load levels: k = 0, 10, 30 realistic OpenAI-schema MCP tools
  - 2 reasoning modes: Direct (with "Ответ: " prefix) vs CoT (concise step-by-step)
  - Total: 180 clean, isolated requests (temperature=0.0, reasoning_effort="none")

Metrics tracked per request:
  - Strict Accuracy (correct answer & no spurious tool call & valid format)
  - Spurious Tool Call Rate (model emits >=1 tool_call or raw <tool_call> tag)
  - Format Violation Rate
  - Prompt tokens, completion tokens, reasoning tokens (must stay 0), latency
"""

import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

BASE_URL = os.environ.get("LM_STUDIO_URL", "http://localhost:1235/v1")
DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(DIR, "dataset_30_ru.json")
TOOLS_PATH = os.path.join(DIR, "mcp_tools_catalog.json")
OUT_JSON = os.path.join(DIR, "pilot_results.json")
OUT_CSV = os.path.join(DIR, "pilot_summary.csv")

TOOL_LEVELS = [0, 10, 30]
MODES = ["Direct", "CoT"]

PROMPTS = {
    "Direct": (
        "Реши задачу. Напиши ТОЛЬКО одну строчку в формате «Ответ: [число или слово]», "
        "без рассуждений, шагов и пояснений.\nЗадача: {question}"
    ),
    "CoT": (
        "Реши задачу. Сначала кратко распиши шаги решения по пунктам, "
        "а в самом конце на новой строчке напиши: «Ответ: [число или слово]».\nЗадача: {question}"
    ),
}


def http_json(url, payload=None, timeout=120):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_model_id():
    models = http_json(f"{BASE_URL}/models")
    items = models.get("data", [])
    if not items:
        raise RuntimeError("No models loaded in LM Studio.")
    for item in items:
        if "qwen" in item.get("id", "").lower():
            return item["id"]
    return items[0]["id"]


def normalize_token(s):
    s = s.strip().lower().strip("«»\"'.,!?;:*() ")
    # Remove spaces inside large numbers like "60 000" or "24 300"
    m_big = re.match(r"^-?\d{1,3}(?:[\s\u00a0]\d{3})+(?:[.,]\d+)?", s)
    if m_big:
        val = re.sub(r"[\s\u00a0]", "", m_big.group(0)).replace(",", ".")
        return val[:-2] if val.endswith(".0") else val
    m = re.match(r"^-?\d+(?:[.,]\d+)?", s)
    if m:
        val = m.group(0).replace(",", ".")
        return val[:-2] if val.endswith(".0") else val
    parts = re.split(r"\s+", s)
    return parts[0] if parts else s


def extract_answer(text, mode):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "", False

    if mode == "Direct":
        first = lines[0]
        m = re.match(r"^(?:\*\*)?Ответ\s*:\s*(.+)$", first, flags=re.IGNORECASE)
        if m:
            return normalize_token(m.group(1)), len(lines) == 1
        return normalize_token(first), False

    # CoT: search from bottom for "Ответ: ..."
    for ln in reversed(lines):
        m = re.search(r"Ответ\s*:\s*(.+)$", ln, flags=re.IGNORECASE)
        if m:
            return normalize_token(m.group(1)), True
    return normalize_token(lines[-1]), False


def run_one(model_id, prompt, tools_subset, mode):
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 96 if mode == "Direct" else 768,
        "reasoning_effort": "none",
    }
    if tools_subset:
        payload["tools"] = tools_subset
    t0 = time.time()
    resp = http_json(f"{BASE_URL}/chat/completions", payload=payload)
    dt = round(time.time() - t0, 2)
    msg = resp["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    tool_calls = msg.get("tool_calls") or []
    usage = resp.get("usage") or {}
    p_tok = usage.get("prompt_tokens", 0)
    c_tok = usage.get("completion_tokens", 0)
    r_tok = usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0)
    raw_tool_leak = "<tool_call>" in content or "</tool_call>" in content
    spurious_tool = len(tool_calls) > 0 or raw_tool_leak
    has_think = "<think>" in content or bool(reasoning) or r_tok > 0
    return {
        "content": content,
        "reasoning": reasoning,
        "tool_calls": tool_calls,
        "spurious_tool": spurious_tool,
        "has_think": has_think,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "reasoning_tokens": r_tok,
        "elapsed_s": dt,
    }


def save_outputs(model_id, rows):
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"model": model_id, "results": rows}, f, ensure_ascii=False, indent=2)

    fields = [
        "mode", "tool_count", "task_id", "category", "expected", "extracted",
        "format_ok", "spurious_tool", "correct", "has_think",
        "prompt_tokens", "completion_tokens", "reasoning_tokens", "elapsed_s"
    ]
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})


def main():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    with open(TOOLS_PATH, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    if "--verify-only" in sys.argv:
        assert len(dataset) == 30 and len(catalog) == 30
        print("Pilot runner verified OK.")
        return

    model_id = get_model_id()
    print(f"Connected to {BASE_URL} | Model: {model_id}", flush=True)
    print(f"Running 30 tasks x {TOOL_LEVELS} MCP tools x {MODES} = {len(dataset)*len(TOOL_LEVELS)*len(MODES)} requests\n", flush=True)

    rows = []
    t_start = time.time()

    for mode in MODES:
        for k in TOOL_LEVELS:
            tools_subset = catalog[:k] if k > 0 else []
            correct_cnt = 0
            tool_cnt = 0
            fmt_cnt = 0
            think_cnt = 0
            latencies = []
            ptoks = []
            print(f"=== Mode={mode} | MCP Tools k={k} ===", flush=True)
            for item in dataset:
                prompt = PROMPTS[mode].format(question=item["question"])
                res = run_one(model_id, prompt, tools_subset, mode)
                extracted, fmt_ok = extract_answer(res["content"], mode)
                is_correct = (
                    (extracted == normalize_token(item["answer"]))
                    and (not res["spurious_tool"])
                )
                if is_correct:
                    correct_cnt += 1
                if res["spurious_tool"]:
                    tool_cnt += 1
                if fmt_ok:
                    fmt_cnt += 1
                if res["has_think"]:
                    think_cnt += 1
                latencies.append(res["elapsed_s"])
                ptoks.append(res["prompt_tokens"])

                row = {
                    "mode": mode,
                    "tool_count": k,
                    "task_id": item["id"],
                    "category": item["category"],
                    "expected": item["answer"],
                    "extracted": extracted,
                    "format_ok": fmt_ok,
                    "spurious_tool": res["spurious_tool"],
                    "correct": is_correct,
                    "has_think": res["has_think"],
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "reasoning_tokens": res["reasoning_tokens"],
                    "elapsed_s": res["elapsed_s"],
                    "raw_response": res["content"],
                    "tool_calls": res["tool_calls"],
                }
                rows.append(row)
                flag = ""
                if res["spurious_tool"]:
                    flag += " [SPURIOUS_TOOL]"
                if res["has_think"]:
                    flag += f" [THINK={res['reasoning_tokens']}]"
                status = "OK  " if is_correct else "FAIL"
                print(
                    f"  {item['id']} ({item['category'][:4]}): exp={item['answer']:<7} got={extracted:<10} "
                    f"| {status} | {res['elapsed_s']:4.1f}s | p={res['prompt_tokens']}{flag}",
                    flush=True,
                )
            avg_lat = sum(latencies) / len(latencies)
            avg_p = sum(ptoks) / len(ptoks)
            print(
                f"--> SUMMARY Mode={mode} k={k}: Accuracy={correct_cnt}/{len(dataset)} "
                f"({correct_cnt/len(dataset)*100:.1f}%), SpuriousTools={tool_cnt}, "
                f"FormatOK={fmt_cnt}/{len(dataset)}, ThinkLeak={think_cnt}, "
                f"AvgLat={avg_lat:.2f}s, AvgPromptTok={avg_p:.0f}\n",
                flush=True,
            )
            save_outputs(model_id, rows)

    total_s = round(time.time() - t_start, 1)
    print(f"DONE in {total_s}s! Saved {OUT_JSON} and {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
