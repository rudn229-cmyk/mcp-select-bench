"""
Cross-model analysis for MCP-Select-Bench v1 (480 total runs across 3 model families).
"""

import json
import os

DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(DIR, "results") if os.path.isdir(os.path.join(DIR, "results")) else DIR
MODELS = [
    ("Qwen3.5-4B", "results_qwen3.5-4b.json"),
    ("Ministral-8B-2410", "results_ministral-8b-instruct-2410.json"),
    ("Llama-3.1-8B", "results_meta-llama-3.1-8b-instruct.json"),
]

print("=== SUMMARY MATRIX ===")
for label, fname in MODELS:
    with open(os.path.join(RES_DIR, fname), encoding="utf-8") as f:
        rows = json.load(f)["results"]
    print(f"\nModel: {label} (total={len(rows)})")
    for k in [5, 15, 30, 60]:
        sub = [r for r in rows if r["k"] == k]
        pos = [r for r in sub if r["type"] == "positive"]
        neg = [r for r in sub if r["type"] == "negative"]
        pos_ok = sum(r["strict_ok"] for r in pos)
        neg_ok = sum(r["strict_ok"] for r in neg)
        fp_rate = (len(neg) - neg_ok) / len(neg) * 100
        avg_p = sum(r["prompt_tokens"] for r in sub) / len(sub)
        med_l = sorted(r["elapsed_s"] for r in sub)[len(sub) // 2]
        print(
            f"  k={k:2d} | Pos={pos_ok:2d}/30 ({pos_ok/30*100:5.1f}%) | "
            f"Abstain={neg_ok:2d}/10 (FP={fp_rate:5.1f}%) | "
            f"Overall={pos_ok+neg_ok:2d}/40 ({(pos_ok+neg_ok)/40*100:5.1f}%) | "
            f"AvgPromptTok={avg_p:5.0f} | MedLat={med_l:4.2f}s"
        )

print("\n=== FALSE POSITIVE EXAMPLES (HIGHLIGHTING UNSAFE SIDE EFFECTS) ===")
for label, fname in MODELS:
    with open(os.path.join(RES_DIR, fname), encoding="utf-8") as f:
        rows = json.load(f)["results"]
    fps = [r for r in rows if r["type"] == "negative" and not r["strict_ok"]]
    print(f"\n--- {label}: {len(fps)}/40 false positives on traps ---")
    # Count which tools were wrongly triggered
    counts = {}
    for r in fps:
        t = r["called_tools"]
        counts[t] = counts.get(t, 0) + 1
    print("  Wrongly triggered tools:", sorted(counts.items(), key=lambda x: -x[1]))
    for r in fps[:6]:
        print(f"  [k={r['k']:2d} {r['task_id']}] called={r['called_tools']} | args={r['raw_args'][:140]}")
