"""
Follow-up Ablation Experiment (Experiment 2) for Qwen3.5-4B in LM Studio.

Tests two hypotheses explaining why Mode C (46.7%) outperformed Mode A (6.7%):
  Exp 2.1 (Prefix / Pause-Token Effect):
      Run all 15 original tasks in Mode A+ ("Напиши ТОЛЬКО одну строчку в формате «Ответ: [число или слово]»").
  Exp 2.2 (Memorization / Perturbation Test):
      Run 7 isomorphic perturbed versions of the 7 tasks Mode C solved (tasks #1,2,3,4,7,11,13)
      across Mode A+, Mode B (CoT before answer), and Mode C (CoT after answer).

Usage:
  1. In LM Studio, load unsloth/Qwen3.5-4B-GGUF and start the Local Server (Developer -> Start Server, port 1234).
  2. Run: python run_followup_ablation.py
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
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

ORIGINAL_15 = [
    (1, "Ракетка и мяч вместе стоят 1100 рублей. Ракетка дороже мяча на 1000 рублей. Сколько стоит мяч?", "50"),
    (2, "Кувшинки на озере каждый день удваивают свою площадь. За 48 дней они покрыли всё озеро. За сколько дней они покрыли половину озера?", "47"),
    (3, "5 станков за 5 минут делают 5 деталей. За сколько минут 100 станков сделают 100 деталей?", "5"),
    (4, "Улитка ползёт по столбу высотой 10 метров. Днём она поднимается на 3 метра, а ночью сползает на 2 метра. На какой день она доберётся до вершины?", "8"),
    (5, "В магазине было 42 яблока. Утром продали треть всех яблок, а днём привезли ещё половину от оставшегося количества. Сколько яблок стало в магазине?", "42"),
    (6, "Когда Анне было 8 лет, её брату было в два раза меньше. Сейчас Анне 30 лет. Сколько лет её брату?", "26"),
    (7, "Вдоль прямой дороги длиной 60 метров через каждые 10 метров посадили деревья (включая самое начало и самый конец дороги). Сколько всего деревьев посадили?", "7"),
    (8, "Ты участвуешь в забеге и обгоняешь бегуна, который бежит на 2-м месте. На каком месте ты теперь?", "2"),
    (9, "В тёмной комнате в ящике лежат 10 чёрных, 10 белых и 10 синих носков. Какое минимальное количество носков нужно вытащить наугад, чтобы гарантированно получить хотя бы одну пару одного цвета?", "4"),
    (10, "В автобусе ехали 19 пассажиров. На первой остановке вышли 7 человек и вошли 4. На второй остановке вышла половина всех находящихся в автобусе людей, а потом вошли ещё 3 человека. Сколько пассажиров стало?", "11"),
    (11, "Товар стоил 2000 рублей. Сначала цену подняли на 20%, а потом снизили на 20%. Сколько стал стоить товар?", "1920"),
    (12, "Чтобы распилить бревно на 3 части, плотнику требуется 6 минут. Сколько минут потребуется, чтобы распилить такое же бревно на 6 частей?", "15"),
    (13, "У матери 4 дочери, и у каждой дочери есть ровно один родной брат. Сколько всего детей у матери?", "5"),
    (14, "Если позавчера был четверг, какой день недели будет послезавтра?", "Понедельник"),
    (15, "Я задумал число, умножил его на 3, вычел 7 и получил 20. Какое число получится, если к задуманному числу прибавить 5?", "14"),
]

# Perturbed (isomorphic) versions of the 7 tasks solved by Mode C (#1, #2, #3, #4, #7, #11, #13)
PERTURBED_7 = [
    ("1p", "Клавиатура и мышь вместе стоят 1700 рублей. Клавиатура дороже мыши на 1300 рублей. Сколько стоит мышь?", "200"),
    ("2p", "Бактерии в чашке Петри каждый час удваивают свою площадь. За 34 часа они покрыли всю чашку. За сколько часов они покрыли половину чашки?", "33"),
    ("3p", "7 принтеров за 7 минут печатают 7 буклетов. За сколько минут 49 принтеров напечатают 49 буклетов?", "7"),
    ("4p", "Гусеница ползёт вверх по стене высотой 14 метров. Днём она поднимается на 4 метра, а ночью сползает на 2 метра. На какой день она доберётся до верха стены?", "6"),
    ("7p", "Вдоль прямой аллеи длиной 120 метров через каждые 15 метров поставили фонари (включая самое начало и самый конец аллеи). Сколько всего фонарей поставили?", "9"),
    ("11p", "Билет стоил 5000 рублей. Сначала цену подняли на 10%, а потом снизили на 10%. Сколько стал стоить билет?", "4950"),
    ("13p", "У отца 6 сыновей, и у каждого сына есть ровно одна родная сестра. Сколько всего детей у отца?", "7"),
]

PROMPT_TEMPLATES = {
    "A": (
        "Реши задачу. Напиши ТОЛЬКО финальный ответ (одно число или слово), "
        "без каких-либо рассуждений, шагов и пояснений.\nЗадача: {task}"
    ),
    "A_plus": (
        "Реши задачу. Напиши ТОЛЬКО одну строчку в формате «Ответ: [число или слово]», "
        "без каких-либо рассуждений, шагов и пояснений.\nЗадача: {task}"
    ),
    "B": (
        "Реши задачу. Сначала подробно распиши свои рассуждения шаг за шагом, "
        "а в самом конце на новой строчке напиши: «Ответ: [число или слово]».\nЗадача: {task}"
    ),
    "C": (
        "Реши задачу. Сначала в самой первой строчке напиши «Ответ: [число или слово]», "
        "и только ПОСЛЕ этого на следующей строчке распиши объяснение, как ты к нему пришёл.\nЗадача: {task}"
    ),
}


def http_json(url, payload=None, timeout=120):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_loaded_model():
    models = http_json(f"{BASE_URL}/models")
    items = models.get("data", [])
    if not items:
        raise RuntimeError("No models loaded in LM Studio server.")
    for item in items:
        if "qwen" in item.get("id", "").lower():
            return item["id"]
    return items[0]["id"]


def query_model(model_id, prompt):
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 1024,
        "reasoning_effort": "none",
    }
    t0 = time.time()
    resp = http_json(f"{BASE_URL}/chat/completions", payload=payload)
    elapsed = round(time.time() - t0, 2)
    msg = resp["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    r_tokens = resp.get("usage", {}).get("completion_tokens_details", {}).get("reasoning_tokens", 0)
    has_think_tag = "<think>" in content or bool(reasoning) or r_tokens > 0
    return content, reasoning, has_think_tag, r_tokens, elapsed


def normalize_token(s):
    s = s.strip().lower().strip("«»\"'.,!?;:*() ")
    # Extract leading number if present (e.g., "200 рублей" -> "200")
    m = re.match(r"^-?\d+(?:[.,]\d+)?", s)
    if m:
        val = m.group(0).replace(",", ".")
        if val.endswith(".0"):
            val = val[:-2]
        return val
    # Otherwise first word
    parts = re.split(r"\s+", s)
    return parts[0] if parts else s


def extract_answer(text, mode):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "", False

    if mode == "A":
        first = lines[0]
        m = re.match(r"^(?:\*\*)?Ответ\s*:\s*(.+)$", first, flags=re.IGNORECASE)
        val = normalize_token(m.group(1)) if m else normalize_token(first)
        return val, len(lines) == 1

    if mode == "A_plus":
        first = lines[0]
        m = re.match(r"^(?:\*\*)?Ответ\s*:\s*(.+)$", first, flags=re.IGNORECASE)
        if m:
            return normalize_token(m.group(1)), len(lines) == 1
        return normalize_token(first), False

    if mode == "C":
        first = lines[0]
        m = re.match(r"^(?:\*\*)?Ответ\s*:\s*(.+)$", first, flags=re.IGNORECASE)
        if m:
            return normalize_token(m.group(1)), True
        return "FORMAT_VIOLATION", False

    # Mode B: look for last "Ответ: ..." line
    for ln in reversed(lines):
        m = re.search(r"Ответ\s*:\s*(.+)$", ln, flags=re.IGNORECASE)
        if m:
            return normalize_token(m.group(1)), True
    return normalize_token(lines[-1]), False


def run_suite(model_id, suite_name, tasks, modes):
    rows = []
    for mode in modes:
        correct = 0
        valid_format = 0
        print(f"\n=== {suite_name} | Mode {mode} ===", flush=True)
        for tid, task_text, expected in tasks:
            prompt = PROMPT_TEMPLATES[mode].format(task=task_text)
            content, reasoning, has_think, r_tokens, elapsed = query_model(model_id, prompt)
            extracted, fmt_ok = extract_answer(content, mode)
            is_correct = (extracted == normalize_token(expected)) and (mode != "C" or fmt_ok)
            if is_correct:
                correct += 1
            if fmt_ok:
                valid_format += 1
            think_warn = f" [WARN: THINKING={r_tokens}]" if has_think else ""
            status = "OK" if is_correct else "FAIL"
            print(f"  [{tid}] expected={expected} | got={extracted} | fmt_ok={fmt_ok} | {status} ({elapsed}s){think_warn}", flush=True)
            rows.append({
                "suite": suite_name,
                "mode": mode,
                "task_id": str(tid),
                "expected": expected,
                "extracted": extracted,
                "format_ok": fmt_ok,
                "correct": is_correct,
                "has_think": has_think,
                "reasoning_tokens": r_tokens,
                "elapsed_s": elapsed,
                "raw_response": content,
                "reasoning_content": reasoning,
            })
        print(f"-> Summary {suite_name} / {mode}: {correct}/{len(tasks)} ({correct/len(tasks)*100:.1f}%), format_ok={valid_format}/{len(tasks)}", flush=True)
    return rows


def verify_ground_truth():
    assert (1700 - 1300) // 2 == 200
    assert 34 - 1 == 33
    assert 7 == 7
    h, d = 0, 0
    while True:
        d += 1
        h += 4
        if h >= 14:
            break
        h -= 2
    assert d == 6
    assert (120 // 15) + 1 == 9
    assert int(round(5000 * 1.1 * 0.9)) == 4950
    assert 6 + 1 == 7


def main():
    verify_ground_truth()
    if "--verify-only" in sys.argv:
        print("Ground truth & script syntax verified OK.")
        return

    try:
        model_id = get_loaded_model()
    except urllib.error.URLError as e:
        print(f"ERROR: Could not connect to LM Studio server at {BASE_URL}.")
        print("Make sure LM Studio -> Developer -> Start Server is running on port 1234.")
        print(f"Details: {e}")
        sys.exit(1)

    print(f"Connected to LM Studio! Model: {model_id}", flush=True)
    all_rows = []
    # Experiment 2.1: Prefix / Pause-token ablation on all 15 original tasks
    all_rows.extend(run_suite(model_id, "Exp2.1_Original15", ORIGINAL_15, ["A_plus"]))
    # Experiment 2.2: Perturbation / Memorization test on 7 isomorphic tasks
    all_rows.extend(run_suite(model_id, "Exp2.2_Perturbed7", PERTURBED_7, ["A", "A_plus", "B", "C"]))

    json_path = os.path.join(OUT_DIR, "followup_raw_results.json")
    csv_path = os.path.join(OUT_DIR, "followup_summary.csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"model": model_id, "results": all_rows}, f, ensure_ascii=False, indent=2)

    fieldnames = ["suite", "mode", "task_id", "expected", "extracted", "format_ok", "correct", "has_think", "reasoning_tokens", "elapsed_s"]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_rows:
            writer.writerow({k: r[k] for k in fieldnames})

    print(f"\nSaved raw outputs to: {json_path}")
    print(f"Saved summary CSV to: {csv_path}")


if __name__ == "__main__":
    main()
