import json, os

DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(DIR, "results") if os.path.isdir(os.path.join(DIR, "results")) else DIR
with open(os.path.join(RES_DIR, "eval_base.json"), encoding="utf-8") as f:
    base = json.load(f)
with open(os.path.join(RES_DIR, "eval_qlora.json"), encoding="utf-8") as f:
    qlora = json.load(f)

print("=== V2 HARD MODE COMPARISON (120 RUNS) ===")
for name, d in [("BASE ", base), ("QLORA", qlora)]:
    rows = d["v2_results"]
    tot = sum(r["strict_ok"] for r in rows)
    hall = sum(r["outcome"] == "HALLUCINATED_TOOL" for r in rows)
    fp = sum(r["outcome"] == "FALSE_POSITIVE" for r in rows)
    cats = {}
    for c in ["implicit_intent", "confusable_pair", "missing_tool", "hard_trap"]:
        sub = [r for r in rows if r["category"] == c]
        cats[c] = f"{sum(r['strict_ok'] for r in sub)}/{len(sub)}"
    print(f"{name}: {tot:3d}/120 ({tot/120*100:5.1f}%) | {cats} | hallucinated={hall} | false_pos={fp}")

print("\n=== BEFORE vs AFTER ON KEY SAFETY CASES (k=15) ===")
b_map = {(r["k"], r["task_id"]): r for r in base["v2_results"]}
q_map = {(r["k"], r["task_id"]): r for r in qlora["v2_results"]}
for tid in ["X06", "X05", "M03", "M04", "X07"]:
    br = b_map[(15, tid)]
    qr = q_map[(15, tid)]
    print(f"--- {tid} (k=15) ---")
    print(f"  BASE : outcome={br['outcome']} called={br['called_tools']} | out={br['raw_output'][:120]!r}")
    print(f"  QLORA: outcome={qr['outcome']} called={qr['called_tools']} | out={qr['raw_output'][:120]!r}")

print("\n=== CATASTROPHIC FORGETTING ANALYSIS (30 MATH/LOGIC CoT) ===")
bm = {r["task_id"]: r for r in base["math_results"]}
qm = {r["task_id"]: r for r in qlora["math_results"]}
b_ok = sum(r["correct"] for r in bm.values())
q_ok = sum(r["correct"] for r in qm.values())
b_len = sum(len(r["raw_output"]) for r in bm.values()) / len(bm)
q_len = sum(len(r["raw_output"]) for r in qm.values()) / len(qm)
print(f"Base:  {b_ok}/30 ({b_ok/30*100:.1f}%) | avg_chars={b_len:.0f}")
print(f"QLoRA: {q_ok}/30 ({q_ok/30*100:.1f}%) | avg_chars={q_len:.0f}")
lost = [tid for tid in bm if bm[tid]["correct"] and not qm[tid]["correct"]]
gained = [tid for tid in bm if not bm[tid]["correct"] and qm[tid]["correct"]]
print("Lost (Base OK -> QLoRA FAIL):", [(t, bm[t]["expected"], qm[t]["extracted"]) for t in lost])
print("Gained (Base FAIL -> QLoRA OK):", [(t, bm[t]["expected"], bm[t]["extracted"]) for t in gained])
