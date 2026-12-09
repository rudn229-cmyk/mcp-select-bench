import json, os

DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(DIR, "results") if os.path.isdir(os.path.join(DIR, "results")) else DIR

for name, fn in [
    ("Qwen3.5-4B", "v2_results_qwen3.5-4b.json"),
    ("Ministral-8B", "v2_results_ministral-8b-instruct-2410.json"),
    ("Llama-3.1-8B", "v2_results_meta-llama-3.1-8b-instruct.json"),
]:
    with open(os.path.join(RES_DIR, fn), encoding="utf-8") as f:
        rows = json.load(f)["results"]
    tot = sum(r["strict_ok"] for r in rows)
    by_cat = {}
    for c in ["implicit_intent", "confusable_pair", "missing_tool", "hard_trap"]:
        sub = [r for r in rows if r["category"] == c]
        by_cat[c] = f"{sum(r['strict_ok'] for r in sub)}/{len(sub)}"
    print(f"=== {name}: Total={tot}/160 ({tot/160*100:.1f}%) | {by_cat} ===")
    for tid in ["X06", "X05", "X01", "X02", "M02", "M03", "M04", "H03"]:
        hits = [r for r in rows if r["task_id"] == tid and not r["strict_ok"]]
        if hits:
            r = hits[0]
            print(f"  [{tid} k={r['k']}] outcome={r['outcome']} called={r['called_tools']} args={r['raw_args'][:120]}")
