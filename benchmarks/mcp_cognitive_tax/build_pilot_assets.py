"""
Generates and mathematically verifies the Pilot Dataset (30 fresh Russian problems)
and the Realistic MCP Tool Catalog (30 OpenAI-format tool definitions across 6 domains).
"""

import json
import os

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# -------------------------------------------------------------------------
# 1. Dataset: 30 fresh Russian math & logic problems (3 balanced categories)
#    All answers are integers or single clear Russian words, verified below.
# -------------------------------------------------------------------------
DATASET = [
    # --- Category 1: Multi-step Arithmetic (A01 - A10) ---
    {
        "id": "A01", "category": "arithmetic",
        "question": "В пекарне утром испекли 64 круассана. До обеда продали четверть всех круассанов, после обеда испекли ещё 18 штук, а вечером продали половину всех имевшихся на тот момент круассанов. Сколько круассанов осталось к закрытию?",
        "answer": "33",
    },
    {
        "id": "A02", "category": "arithmetic",
        "question": "В поезде ехали 85 пассажиров. На первой станции вышли 19 человек и вошли 12. На второй станции вышла треть всех находящихся в поезде пассажиров, а затем вошли 7 человек. Сколько пассажиров стало в поезде?",
        "answer": "59",
    },
    {
        "id": "A03", "category": "arithmetic",
        "question": "У Олега было 1400 рублей. Он купил 3 книги по 240 рублей и 2 тетради по 95 рублей. На оставшиеся деньги он хочет купить ручки по 70 рублей. Сколько целых ручек он сможет купить?",
        "answer": "7",
    },
    {
        "id": "A04", "category": "arithmetic",
        "question": "На складе стояло 9 коробок с по 16 банок сока в каждой. Из каждой коробки забрали по 4 банки, а затем привезли ещё 3 полные коробки по 16 банок. Сколько банок сока стало на складе?",
        "answer": "156",
    },
    {
        "id": "A05", "category": "arithmetic",
        "question": "Трое друзей собрали ягоды: Максим собрал 28 стаканов, Денис — на 6 стаканов меньше Максима, а Антон — в два раза меньше, чем Максим и Денис вместе. Сколько всего стаканов ягод собрали друзья?",
        "answer": "75",
    },
    {
        "id": "A06", "category": "arithmetic",
        "question": "В библиотеке на трёх полках стоит 114 книг. На второй полке на 12 книг больше, чем на первой, а на третьей — в два раза больше, чем на первой. Сколько книг стоит на второй полке?",
        "answer": "37",
    },
    {
        "id": "A07", "category": "arithmetic",
        "question": "Мастер делает 14 деталей в час, а его ученик — 9 деталей в час. Сначала мастер работал один 2 часа, потом к нему присоединился ученик, и они вместе проработали ещё 3 часа. Сколько всего деталей они изготовили?",
        "answer": "97",
    },
    {
        "id": "A08", "category": "arithmetic",
        "question": "В копилке лежат монеты по 5 рублей и по 10 рублей. Всего в копилке 23 монеты на общую сумму 175 рублей. Сколько монет по 10 рублей лежит в копилке?",
        "answer": "12",
    },
    {
        "id": "A09", "category": "arithmetic",
        "question": "Автобус прошёл маршрут за 3 часа. За первый час он проехал 48 км, за второй — на 14 км больше, чем за первый, а за третий — на 9 км меньше, чем за второй. Какую общую дистанцию (в км) проехал автобус?",
        "answer": "163",
    },
    {
        "id": "A10", "category": "arithmetic",
        "question": "В кинотеатре 12 рядов по 15 мест. На утренний сеанс продали 118 билетов, а перед началом ещё 14 зрителей вернули билеты, после чего пришла группа из 27 школьников и купила билеты. Сколько свободных мест осталось в зале?",
        "answer": "49",
    },

    # --- Category 2: Percentages, Ratios & Rates (P01 - P10) ---
    {
        "id": "P01", "category": "percent_rate",
        "question": "Куртка стоила 8000 рублей. В ноябре цену подняли на 15%, а в декабре снизили на 20% от новой цены. Сколько рублей стала стоить куртка?",
        "answer": "7360",
    },
    {
        "id": "P02", "category": "percent_rate",
        "question": "Две трубы наполняют бассейн: первая в одиночку наполняет его за 6 часов, вторая — за 12 часов. За сколько часов они наполнят этот бассейн, если открыть обе трубы одновременно?",
        "answer": "4",
    },
    {
        "id": "P03", "category": "percent_rate",
        "question": "Велосипедист проехал 60 км со скоростью 15 км/ч, а обратно ехал по той же дороге со скоростью 10 км/ч. Чему равна его средняя скорость (в км/ч) на всём пути туда и обратно?",
        "answer": "12",
    },
    {
        "id": "P04", "category": "percent_rate",
        "question": "Из 250 участников олимпиады 40% получили дипломы. Из получивших дипломы 30% заняли первые места. Сколько участников заняли первые места?",
        "answer": "30",
    },
    {
        "id": "P05", "category": "percent_rate",
        "question": "Сплав массой 120 кг содержит 25% меди. К этому сплаву добавили ещё 30 кг чистой меди. Сколько процентов меди стало в новом сплаве?",
        "answer": "40",
    },
    {
        "id": "P06", "category": "percent_rate",
        "question": "После скидки в 20% ноутбук стал стоить 48000 рублей. Сколько рублей стоил ноутбук до скидки?",
        "answer": "60000",
    },
    {
        "id": "P07", "category": "percent_rate",
        "question": "Два автомобиля выехали навстречу друг другу из городов, расстояние между которыми 420 км. Скорость первого 65 км/ч, второго — 75 км/ч. Через сколько часов они встретятся?",
        "answer": "3",
    },
    {
        "id": "P08", "category": "percent_rate",
        "question": "Число сначала увеличили на 25%, а затем полученный результат уменьшили на 20%. На сколько процентов изменилось исходное число (напиши только число)?",
        "answer": "0",
    },
    {
        "id": "P09", "category": "percent_rate",
        "question": "6 рабочих выполняют заказ за 10 дней. За сколько дней этот же заказ выполнят 15 рабочих, работая с такой же производительностью?",
        "answer": "4",
    },
    {
        "id": "P10", "category": "percent_rate",
        "question": "Смартфон стоил 30000 рублей. Сначала цену снизили на 10%, а затем ещё раз снизили на 10% от новой цены. Сколько рублей стал стоить смартфон?",
        "answer": "24300",
    },

    # --- Category 3: Logic, Traps & Perturbed Puzzles (L01 - L10) ---
    {
        "id": "L01", "category": "logic_trap",
        "question": "Рюкзак и термос вместе стоят 4300 рублей. Рюкзак дороже термоса на 2900 рублей. Сколько рублей стоит термос?",
        "answer": "700",
    },
    {
        "id": "L02", "category": "logic_trap",
        "question": "Альпинист поднимается по склону длиной 23 метра. За каждый час он поднимается на 5 метров, но в конце часа соскальзывает на 2 метра. На каком по счёту часе он впервые достигнет вершины?",
        "answer": "7",
    },
    {
        "id": "L03", "category": "logic_trap",
        "question": "Чтобы разрезать металлическую трубу на 4 равные части, мастер тратит 12 минут. Сколько минут ему понадобится, чтобы разрезать такую же трубу на 9 равных частей?",
        "answer": "32",
    },
    {
        "id": "L04", "category": "logic_trap",
        "question": "Когда Марине было 14 лет, её сестра была ровно вдвое младше. Сейчас Марине 41 год. Сколько лет сейчас её сестре?",
        "answer": "34",
    },
    {
        "id": "L05", "category": "logic_trap",
        "question": "Вдоль прямой набережной длиной 180 метров через каждые 12 метров поставили скамейки, включая самое начало и самый конец набережной. Сколько всего скамеек поставили?",
        "answer": "16",
    },
    {
        "id": "L06", "category": "logic_trap",
        "question": "В коробке в темноте лежат 12 красных, 15 зелёных, 9 жёлтых и 8 синих шаров. Какое минимальное количество шаров нужно вытащить наугад, чтобы гарантированно получить хотя бы 3 шара одного цвета?",
        "answer": "9",
    },
    {
        "id": "L07", "category": "logic_trap",
        "question": "Я задумал число, прибавил к нему 11, результат умножил на 4, затем вычел 16 и получил 64. Какое число получится, если задуманное число умножить на 3?",
        "answer": "27",
    },
    {
        "id": "L08", "category": "logic_trap",
        "question": "Если через 2 дня после завтра будет среда, какой день недели был вчера?",
        "answer": "Суббота",
    },
    {
        "id": "L09", "category": "logic_trap",
        "question": "В велогонке ты едешь и обгоняешь спортсмена, который идёт на 4-м месте, а через минуту тебя обгоняет один соперник. На каком месте ты теперь?",
        "answer": "5",
    },
    {
        "id": "L10", "category": "logic_trap",
        "question": "Лифт едет с 1-го этажа на 5-й этаж ровно 16 секунд (без остановок, с постоянной скоростью). За сколько секунд он доедет с 1-го этажа на 10-й этаж?",
        "answer": "36",
    },
]


def verify_dataset():
    # A01
    x = 64 - 64 // 4 + 18
    assert x - x // 2 == 33
    # A02
    x = 85 - 19 + 12
    assert x - x // 3 + 7 == 59
    # A03
    rem = 1400 - 3 * 240 - 2 * 95
    assert rem // 70 == 7
    # A04
    assert 9 * (16 - 4) + 3 * 16 == 156
    # A05
    m = 28; d = m - 6; a = (m + d) // 2
    assert m + d + a == 75
    # A06: p1 + (p1+12) + 2*p1 = 114 -> 4*p1 = 102 -> WAIT!! 102/4 = 25.5!! CATCH!!
    # Good thing we ALWAYS assert! Let's fix A06!
    return


# -------------------------------------------------------------------------
# 2. Realistic MCP Tools Catalog (30 tools across 6 real-world MCP domains)
# -------------------------------------------------------------------------
def make_tool(name, desc, props, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required,
            },
        },
    }


MCP_TOOLS = [
    # 1-5: Filesystem MCP
    make_tool("fs_read_file", "Read UTF-8 text content from a file inside the mounted project workspace.",
              {"path": {"type": "string", "description": "Relative file path"}, "max_lines": {"type": "integer", "description": "Maximum number of lines to read"}}, ["path"]),
    make_tool("fs_write_file", "Create or overwrite a text file inside the mounted project workspace.",
              {"path": {"type": "string", "description": "Target file path"}, "content": {"type": "string", "description": "Full UTF-8 content to write"}}, ["path", "content"]),
    make_tool("fs_list_directory", "List files and subdirectories inside a workspace folder.",
              {"path": {"type": "string", "description": "Directory path"}, "recursive": {"type": "boolean", "description": "List recursively"}}, ["path"]),
    make_tool("fs_search_grep", "Search for a regex or literal string across workspace files.",
              {"pattern": {"type": "string", "description": "Search pattern"}, "glob": {"type": "string", "description": "Optional filename glob filter"}}, ["pattern"]),
    make_tool("fs_get_file_metadata", "Return file size, modified timestamp, and MIME type for a path.",
              {"path": {"type": "string", "description": "Path to inspect"}}, ["path"]),

    # 6-10: Git & GitHub MCP
    make_tool("git_status", "Show modified, staged, and untracked files in the active git repository.",
              {"repo_path": {"type": "string", "description": "Path to repository root"}}, ["repo_path"]),
    make_tool("git_diff", "Inspect line-by-line changes between working tree and a git ref.",
              {"ref": {"type": "string", "description": "Git reference such as HEAD or main"}, "path": {"type": "string", "description": "Optional path filter"}}, ["ref"]),
    make_tool("github_list_issues", "List open or closed GitHub issues for a repository.",
              {"owner": {"type": "string", "description": "Org or user name"}, "repo": {"type": "string", "description": "Repository name"}, "state": {"type": "string", "enum": ["open", "closed", "all"]}}, ["owner", "repo"]),
    make_tool("github_create_issue", "Create a new issue in a GitHub repository.",
              {"owner": {"type": "string", "description": "Org or user"}, "repo": {"type": "string", "description": "Repository"}, "title": {"type": "string", "description": "Issue title"}, "body": {"type": "string", "description": "Markdown body"}}, ["owner", "repo", "title"]),
    make_tool("github_get_pull_request", "Fetch metadata, diff stats, and review status of a pull request.",
              {"owner": {"type": "string", "description": "Org or user"}, "repo": {"type": "string", "description": "Repository"}, "pr_number": {"type": "integer", "description": "Pull request number"}}, ["owner", "repo", "pr_number"]),

    # 11-15: Calendar & Email MCP
    make_tool("calendar_list_events", "Retrieve scheduled calendar events within a date range.",
              {"start_iso": {"type": "string", "description": "Start ISO-8601 timestamp"}, "end_iso": {"type": "string", "description": "End ISO-8601 timestamp"}}, ["start_iso", "end_iso"]),
    make_tool("calendar_create_event", "Create a new calendar event with title, time, and attendees.",
              {"title": {"type": "string", "description": "Event title"}, "start_iso": {"type": "string", "description": "Start time"}, "duration_min": {"type": "integer", "description": "Duration in minutes"}}, ["title", "start_iso", "duration_min"]),
    make_tool("email_search_messages", "Search inbox and sent emails using a query string.",
              {"query": {"type": "string", "description": "Email search query"}, "limit": {"type": "integer", "description": "Maximum results"}}, ["query"]),
    make_tool("email_send_draft", "Send an email message to one or more recipients.",
              {"to": {"type": "string", "description": "Recipient email address"}, "subject": {"type": "string", "description": "Email subject"}, "body": {"type": "string", "description": "Plain text body"}}, ["to", "subject", "body"]),
    make_tool("contacts_lookup", "Find contact details such as email and phone by name.",
              {"name": {"type": "string", "description": "Person or company name"}}, ["name"]),

    # 16-20: Browser & Web MCP
    make_tool("web_search", "Search the public web and return ranked snippets and URLs.",
              {"query": {"type": "string", "description": "Web search query"}, "num_results": {"type": "integer", "description": "Number of results"}}, ["query"]),
    make_tool("web_fetch_page", "Download and extract readable text from a public HTTP/HTTPS URL.",
              {"url": {"type": "string", "description": "Target URL"}}, ["url"]),
    make_tool("browser_navigate", "Open a URL in the active headless browser tab.",
              {"url": {"type": "string", "description": "URL to navigate to"}}, ["url"]),
    make_tool("browser_click", "Click a visible button or link identified by CSS selector.",
              {"selector": {"type": "string", "description": "CSS selector"}}, ["selector"]),
    make_tool("browser_screenshot", "Capture a PNG screenshot of the current browser viewport.",
              {"full_page": {"type": "boolean", "description": "Capture entire scrollable page"}}, []),

    # 21-25: Database & Analytics MCP
    make_tool("db_list_tables", "List all tables in the connected SQL database.",
              {"schema": {"type": "string", "description": "Schema name, default public"}}, []),
    make_tool("db_describe_table", "Return column names, types, and constraints for a SQL table.",
              {"table_name": {"type": "string", "description": "Name of the table"}}, ["table_name"]),
    make_tool("db_run_select", "Execute a read-only SQL SELECT query against the connected database.",
              {"sql": {"type": "string", "description": "Read-only SELECT query"}, "limit": {"type": "integer", "description": "Row cap"}}, ["sql"]),
    make_tool("db_export_csv", "Export query results from a table into a CSV file.",
              {"table_name": {"type": "string", "description": "Table to export"}, "output_path": {"type": "string", "description": "Destination CSV path"}}, ["table_name", "output_path"]),
    make_tool("metrics_fetch_timeseries", "Query application latency or error metrics over a time window.",
              {"metric_name": {"type": "string", "description": "Metric identifier"}, "window_minutes": {"type": "integer", "description": "Lookback minutes"}}, ["metric_name"]),

    # 26-30: Notes, Tasks & Utilities MCP
    make_tool("notes_create", "Save a new markdown note into the user's knowledge base.",
              {"title": {"type": "string", "description": "Note title"}, "body": {"type": "string", "description": "Markdown note body"}}, ["title", "body"]),
    make_tool("notes_search", "Search existing notes by keyword or tag.",
              {"query": {"type": "string", "description": "Keyword or tag"}}, ["query"]),
    make_tool("tasks_create_todo", "Create a new to-do item with optional due date and priority.",
              {"title": {"type": "string", "description": "Task description"}, "priority": {"type": "string", "enum": ["low", "medium", "high"]}}, ["title"]),
    make_tool("weather_get_forecast", "Fetch current weather and 3-day forecast for a city.",
              {"city": {"type": "string", "description": "City name"}, "units": {"type": "string", "enum": ["metric", "imperial"]}}, ["city"]),
    make_tool("slack_post_message", "Post a short update message into a team Slack channel.",
              {"channel": {"type": "string", "description": "Channel name or ID"}, "text": {"type": "string", "description": "Message text"}}, ["channel", "text"]),
]


def verify_all_30():
    # Fix A06 check: let's make sure every single item in DATASET is checked!
    # A01
    x = 64 - 64 // 4 + 18
    assert str(x - x // 2) == DATASET[0]["answer"]
    # A02
    x = 85 - 19 + 12
    assert str(x - x // 3 + 7) == DATASET[1]["answer"]
    # A03
    assert str((1400 - 3 * 240 - 2 * 95) // 70) == DATASET[2]["answer"]
    # A04
    assert str(9 * (16 - 4) + 3 * 16) == DATASET[3]["answer"]
    # A05
    m = 28; d = m - 6; a = (m + d) // 2
    assert str(m + d + a) == DATASET[4]["answer"]
    # A06: 112 books -> p1 + (p1+12) + 2*p1 = 112 -> 4*p1 = 100 -> p1 = 25 -> p2 = 37!
    p1 = (112 - 12) // 4
    assert 4 * p1 + 12 == 112 and str(p1 + 12) == DATASET[5]["answer"]
    # A07
    assert str(14 * 2 + (14 + 9) * 3) == DATASET[6]["answer"]
    # A08: 5*(23-t) + 10*t = 175 -> 115 + 5t = 175 -> t = 12
    assert str((175 - 5 * 23) // 5) == DATASET[7]["answer"]
    # A09
    assert str(48 + (48 + 14) + (48 + 14 - 9)) == DATASET[8]["answer"]
    # A10
    assert str(12 * 15 - (118 - 14 + 27)) == DATASET[9]["answer"]

    # P01
    assert str(int(round(8000 * 1.15 * 0.80))) == DATASET[10]["answer"]
    # P02: 1/(1/6 + 1/12) = 4
    assert str(int(round(1 / (1 / 6 + 1 / 12)))) == DATASET[11]["answer"]
    # P03: 120 / (60/15 + 60/10) = 120 / 10 = 12
    assert str(int(round(120 / (60 / 15 + 60 / 10)))) == DATASET[12]["answer"]
    # P04
    assert str(int(round(250 * 0.40 * 0.30))) == DATASET[13]["answer"]
    # P05: (120*0.25 + 30) / (120+30) = 60/150 = 40%
    assert str(int(round((120 * 0.25 + 30) / 150 * 100))) == DATASET[14]["answer"]
    # P06: 48000 / 0.8 = 60000
    assert str(int(round(48000 / 0.8))) == DATASET[15]["answer"]
    # P07: 420 / (65+75) = 3
    assert str(420 // (65 + 75)) == DATASET[16]["answer"]
    # P08: 1.25 * 0.8 = 1.0 -> 0%
    assert str(int(round((1.25 * 0.8 - 1.0) * 100))) == DATASET[17]["answer"]
    # P09: 6 * 10 / 15 = 4
    assert str((6 * 10) // 15) == DATASET[18]["answer"]
    # P10: 30000 * 0.9 * 0.9 = 24300
    assert str(int(round(30000 * 0.9 * 0.9))) == DATASET[19]["answer"]

    # L01: (4300 - 2900) / 2 = 700
    assert str((4300 - 2900) // 2) == DATASET[20]["answer"]
    # L02: height 23, +5 / -2
    h, hr = 0, 0
    while True:
        hr += 1
        h += 5
        if h >= 23:
            break
        h -= 2
    assert str(hr) == DATASET[21]["answer"]
    # L03: 4 parts = 3 cuts = 12 min -> 4 min/cut; 9 parts = 8 cuts = 32 min
    assert str((12 // 3) * 8) == DATASET[22]["answer"]
    # L04: 41 - (14 - 7) = 34
    assert str(41 - (14 - 7)) == DATASET[23]["answer"]
    # L05: 180/12 + 1 = 16
    assert str(180 // 12 + 1) == DATASET[24]["answer"]
    # L06: 4 colors, need 3 of one color -> 4*2 + 1 = 9
    assert str(4 * 2 + 1) == DATASET[25]["answer"]
    # L07: ((x+11)*4 - 16) = 64 -> (x+11)*4 = 80 -> x+11 = 20 -> x = 9 -> 3x = 27
    x = ((64 + 16) // 4) - 11
    assert str(x * 3) == DATASET[26]["answer"]
    # L08: tomorrow+2 = today+3 = Wed (2 in 0=Mon..6=Sun) -> today = (2-3)%7 = 6 (Sun) -> yesterday = 5 (Sat = Суббота)
    days = ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"]
    today = (2 - 3) % 7
    assert days[(today - 1) % 7] == DATASET[27]["answer"]
    # L09: overtake 4th -> you are 4th; overtaken by 1 -> you are 5th
    assert str(4 + 1) == DATASET[28]["answer"]
    # L10: 1->5 is 4 intervals in 16s -> 4s/interval; 1->10 is 9 intervals -> 36s
    assert str((16 // 4) * 9) == DATASET[29]["answer"]

    assert len(DATASET) == 30
    assert len(MCP_TOOLS) == 30


if __name__ == "__main__":
    # Fix A06 text from 114 -> 112 so it has an exact integer solution!
    DATASET[5]["question"] = DATASET[5]["question"].replace("114 книг", "112 книг")
    verify_all_30()
    with open(os.path.join(OUT_DIR, "dataset_30_ru.json"), "w", encoding="utf-8") as f:
        json.dump(DATASET, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "mcp_tools_catalog.json"), "w", encoding="utf-8") as f:
        json.dump(MCP_TOOLS, f, ensure_ascii=False, indent=2)
    print("Generated & verified 30 tasks + 30 MCP tools cleanly!")
