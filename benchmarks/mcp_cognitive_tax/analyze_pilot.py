import json
import os
from collections import defaultdict

DIR = os.path.dirname(os.path.abspath(__file__))
RES_PATH = os.path.join(DIR, "results", "pilot_results.json")
if not os.path.exists(RES_PATH):
    RES_PATH = os.path.join(DIR, "pilot_results.json")

with open(RES_PATH, encoding="utf-8") as f:
    data = json.load(f)["results"]

print("=== OVERALL ===")
for mode in ["Direct", "CoT"]:
    for k in [0, 10, 30]:
        sub = [r for r in data if r["mode"] == mode and r["tool_count"] == k]
        acc = sum(r["correct"] for r in sub)
        cats = {}
        for c in ["arithmetic", "percent_rate", "logic_trap"]:
            cs = [r for r in sub if r["category"] == c]
            cats[c] = f"{sum(r['correct'] for r in cs)}/{len(cs)}"
        avg_c = sum(r["completion_tokens"] for r in sub) / len(sub)
        avg_p = sum(r["prompt_tokens"] for r in sub) / len(sub)
        med_l = sorted(r["elapsed_s"] for r in sub)[len(sub) // 2]
        fails = [f"{r['task_id']}({r['extracted']}/{r['expected']})" for r in sub if not r["correct"]]
        print(
            f"{mode:6s} k={k:2d}: {acc:2d}/30 ({acc/30*100:5.1f}%) | cats={cats} | "
            f"p={avg_p:4.0f} c={avg_c:5.1f} med_lat={med_l:4.2f}s | fails={fails if mode == 'CoT' else len(fails)}"
        )

print("\n=== PREDICTION FLIPS ACROSS k=0, 10, 30 ===")
for mode in ["Direct", "CoT"]:
    by_id = defaultdict(dict)
    for r in data:
        if r["mode"] == mode:
            by_id[r["task_id"]][r["tool_count"]] = (r["extracted"], r["correct"])
    changed_pred = 0
    changed_acc = 0
    for tid, d in sorted(by_id.items()):
        preds = [d[0][0], d[10][0], d[30][0]]
        accs = [d[0][1], d[10][1], d[30][1]]
        if len(set(preds)) > 1:
            changed_pred += 1
        if len(set(accs)) > 1:
            changed_acc += 1
            print(f"  {mode} ACCURACY FLIP {tid}: k=0->{d[0]}, k=10->{d[10]}, k=30->{d[30]}")
    print(f"{mode}: {changed_pred}/30 changed exact answer across k; {changed_acc}/30 flipped right/wrong!")

print("\n=== INSPECT ALL CoT ERRORS ===")
for r in data:
    if r["mode"] == "CoT" and not r["correct"]:
        print(f"--- CoT k={r['tool_count']} {r['task_id']} (exp={r['expected']}, got={r['extracted']}, c_tok={r['completion_tokens']}) ---")
        print(r["raw_response"])
        print()
