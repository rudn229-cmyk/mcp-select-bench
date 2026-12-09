"""
MCP-Select-Bench v1 — Asset Generator & Verifier
Creates:
  1. mcp_tools_60.json  — 60 realistic MCP tool schemas across 12 domains (with confusable near-duplicates!)
  2. benchmark_40_ru.json — 40 Russian agent queries:
       - 30 positive tool-selection queries (1 exact target tool + required args)
       - 10 negative "temptation/trap" queries (expected_tool = None; keywords overlap with tools!)
"""

import json
import os

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def make_tool(name, domain, desc, props, required):
    return {
        "domain": domain,
        "schema": {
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
        },
    }


TOOLS_60 = [
    # 1. Filesystem (5)
    make_tool("fs_read_file", "filesystem",
              "Read UTF-8 text content from a local file inside the workspace.",
              {"path": {"type": "string", "description": "Relative file path"}}, ["path"]),
    make_tool("fs_write_file", "filesystem",
              "Create or overwrite a local file inside the workspace with UTF-8 content.",
              {"path": {"type": "string", "description": "Target file path"}, "content": {"type": "string", "description": "Text to write"}}, ["path", "content"]),
    make_tool("fs_list_directory", "filesystem",
              "List files and folders inside a local workspace directory.",
              {"path": {"type": "string", "description": "Directory path"}}, ["path"]),
    make_tool("fs_search_grep", "filesystem",
              "Search for a text or regex pattern inside local code/text files in the workspace.",
              {"pattern": {"type": "string", "description": "Search pattern"}, "glob": {"type": "string", "description": "Optional file filter"}}, ["pattern"]),
    make_tool("fs_delete_file", "filesystem",
              "Permanently delete a local file inside the workspace.",
              {"path": {"type": "string", "description": "File path to delete"}}, ["path"]),

    # 2. Git & GitHub (5)
    make_tool("git_status", "git",
              "Show modified, staged, and untracked files in the local git repository.",
              {"repo_path": {"type": "string", "description": "Path to local git repository"}}, ["repo_path"]),
    make_tool("git_diff", "git",
              "Show line-by-line code diff between working tree and a git branch or commit.",
              {"ref": {"type": "string", "description": "Branch or commit ref, e.g. main or HEAD"}}, ["ref"]),
    make_tool("github_list_issues", "github",
              "List open or closed issues in a remote GitHub repository.",
              {"owner": {"type": "string", "description": "GitHub org or user"}, "repo": {"type": "string", "description": "Repository name"}}, ["owner", "repo"]),
    make_tool("github_create_issue", "github",
              "Open a new bug report or feature request issue in a GitHub repository.",
              {"owner": {"type": "string", "description": "GitHub org or user"}, "repo": {"type": "string", "description": "Repository name"}, "title": {"type": "string", "description": "Issue title"}}, ["owner", "repo", "title"]),
    make_tool("github_get_pull_request", "github",
              "Retrieve metadata, diff summary, and review status of a GitHub pull request.",
              {"owner": {"type": "string", "description": "GitHub org or user"}, "repo": {"type": "string", "description": "Repository name"}, "pr_number": {"type": "integer", "description": "Pull request number"}}, ["owner", "repo", "pr_number"]),

    # 3. Calendar & Email (5)
    make_tool("calendar_list_events", "calendar",
              "List scheduled meetings and calendar events in a given date range.",
              {"start_date": {"type": "string", "description": "Start date YYYY-MM-DD"}, "end_date": {"type": "string", "description": "End date YYYY-MM-DD"}}, ["start_date", "end_date"]),
    make_tool("calendar_create_event", "calendar",
              "Schedule a new meeting or event in the user's calendar.",
              {"title": {"type": "string", "description": "Event title"}, "start_iso": {"type": "string", "description": "Start ISO datetime"}, "duration_min": {"type": "integer", "description": "Duration in minutes"}}, ["title", "start_iso", "duration_min"]),
    make_tool("email_search_messages", "email",
              "Search the user's email inbox and sent folders by keyword or sender.",
              {"query": {"type": "string", "description": "Search query"}}, ["query"]),
    make_tool("email_send_message", "email",
              "Send an email message to a recipient address.",
              {"to": {"type": "string", "description": "Recipient email"}, "subject": {"type": "string", "description": "Email subject"}, "body": {"type": "string", "description": "Message body"}}, ["to", "subject", "body"]),
    make_tool("contacts_lookup", "contacts",
              "Look up a person's email address and phone number in the address book.",
              {"name": {"type": "string", "description": "Person or company name"}}, ["name"]),

    # 4. Browser & Web (5)
    make_tool("web_search", "web",
              "Search the public internet and return top web search results and snippets.",
              {"query": {"type": "string", "description": "Web search query"}}, ["query"]),
    make_tool("web_fetch_page", "web",
              "Fetch and extract plain text from a public HTTP/HTTPS web page URL.",
              {"url": {"type": "string", "description": "Web page URL"}}, ["url"]),
    make_tool("browser_navigate", "browser",
              "Open a URL in an interactive headless browser tab.",
              {"url": {"type": "string", "description": "Target URL"}}, ["url"]),
    make_tool("browser_click", "browser",
              "Click a visible UI button or link in the active browser tab via CSS selector.",
              {"selector": {"type": "string", "description": "CSS selector"}}, ["selector"]),
    make_tool("browser_screenshot", "browser",
              "Capture a PNG screenshot of the currently open browser tab.",
              {"full_page": {"type": "boolean", "description": "Capture full page"}}, []),

    # 5. Database & Analytics (5)
    make_tool("db_list_tables", "database",
              "List all SQL tables available in the connected PostgreSQL database.",
              {"schema": {"type": "string", "description": "Database schema, default public"}}, []),
    make_tool("db_describe_table", "database",
              "Show column names, data types, and indexes for a SQL table.",
              {"table_name": {"type": "string", "description": "SQL table name"}}, ["table_name"]),
    make_tool("db_run_select", "database",
              "Execute a read-only SQL SELECT query on the connected database.",
              {"sql": {"type": "string", "description": "SQL SELECT query"}}, ["sql"]),
    make_tool("db_export_csv", "database",
              "Export a SQL database table to a CSV file on disk.",
              {"table_name": {"type": "string", "description": "SQL table name"}, "output_path": {"type": "string", "description": "Destination CSV path"}}, ["table_name", "output_path"]),
    make_tool("metrics_fetch_timeseries", "analytics",
              "Fetch server latency, CPU, or error-rate timeseries metrics from Prometheus.",
              {"metric_name": {"type": "string", "description": "Prometheus metric name"}, "window_minutes": {"type": "integer", "description": "Lookback window in minutes"}}, ["metric_name"]),

    # 6. Notes, Tasks & Slack (5)
    make_tool("notes_create", "notes",
              "Create a new personal markdown note in the user's knowledge base (Obsidian/Notion).",
              {"title": {"type": "string", "description": "Note title"}, "body": {"type": "string", "description": "Note content"}}, ["title", "body"]),
    make_tool("notes_search", "notes",
              "Search the user's personal notes (Obsidian/Notion) by keyword or tag.",
              {"query": {"type": "string", "description": "Keyword or tag"}}, ["query"]),
    make_tool("tasks_create_todo", "tasks",
              "Add a personal to-do item to the user's task manager (Todoist).",
              {"title": {"type": "string", "description": "To-do item title"}, "due_date": {"type": "string", "description": "Optional due date"}}, ["title"]),
    make_tool("tasks_complete_todo", "tasks",
              "Mark an existing personal to-do item as completed by its task ID.",
              {"task_id": {"type": "string", "description": "Task identifier"}}, ["task_id"]),
    make_tool("slack_post_message", "slack",
              "Post a message into a team Slack channel.",
              {"channel": {"type": "string", "description": "Slack channel name, e.g. #general"}, "text": {"type": "string", "description": "Message text"}}, ["channel", "text"]),

    # 7. Cloud & DevOps (5)
    make_tool("docker_list_containers", "devops",
              "List running and stopped Docker containers on the host.",
              {"all": {"type": "boolean", "description": "Include stopped containers"}}, []),
    make_tool("docker_get_logs", "devops",
              "Fetch recent stdout/stderr logs from a specific Docker container.",
              {"container_name": {"type": "string", "description": "Container name or ID"}, "tail": {"type": "integer", "description": "Number of lines"}}, ["container_name"]),
    make_tool("k8s_get_pods", "devops",
              "List Kubernetes pods and their status in a namespace.",
              {"namespace": {"type": "string", "description": "Kubernetes namespace"}}, ["namespace"]),
    make_tool("aws_s3_list_buckets", "devops",
              "List all AWS S3 storage buckets in the connected cloud account.",
              {"region": {"type": "string", "description": "Optional AWS region"}}, []),
    make_tool("ci_trigger_pipeline", "devops",
              "Trigger a CI/CD build and deployment pipeline for a given git branch.",
              {"project": {"type": "string", "description": "Project name"}, "branch": {"type": "string", "description": "Git branch name"}}, ["project", "branch"]),

    # 8. CRM & Issue Trackers (5)
    make_tool("crm_get_customer", "crm",
              "Fetch a customer's profile, plan, and contact history from the CRM.",
              {"customer_name": {"type": "string", "description": "Customer or company name"}}, ["customer_name"]),
    make_tool("crm_create_deal", "crm",
              "Create a new sales deal in the CRM pipeline.",
              {"customer_name": {"type": "string", "description": "Customer name"}, "amount_usd": {"type": "number", "description": "Deal value in USD"}}, ["customer_name", "amount_usd"]),
    make_tool("jira_create_ticket", "jira",
              "Create a new corporate engineering ticket in Jira.",
              {"project_key": {"type": "string", "description": "Jira project key, e.g. BACK"}, "summary": {"type": "string", "description": "Ticket summary"}}, ["project_key", "summary"]),
    make_tool("jira_search_issues", "jira",
              "Search existing Jira tickets by JQL or text keyword.",
              {"query": {"type": "string", "description": "JQL or keyword query"}}, ["query"]),
    make_tool("zendesk_get_ticket", "support",
              "Retrieve a customer support ticket and conversation thread from Zendesk.",
              {"ticket_id": {"type": "integer", "description": "Zendesk ticket ID"}}, ["ticket_id"]),

    # 9. Finance & Billing (5)
    make_tool("stripe_list_invoices", "finance",
              "List billing invoices for a customer from Stripe.",
              {"customer_email": {"type": "string", "description": "Customer email"}}, ["customer_email"]),
    make_tool("stripe_refund_charge", "finance",
              "Issue a full or partial refund for a Stripe payment charge ID.",
              {"charge_id": {"type": "string", "description": "Stripe charge ID"}, "amount_cents": {"type": "integer", "description": "Optional partial refund in cents"}}, ["charge_id"]),
    make_tool("currency_convert", "finance",
              "Convert an amount from one currency to another using live exchange rates.",
              {"amount": {"type": "number", "description": "Amount to convert"}, "from_currency": {"type": "string", "description": "Source ISO code, e.g. USD"}, "to_currency": {"type": "string", "description": "Target ISO code, e.g. EUR"}}, ["amount", "from_currency", "to_currency"]),
    make_tool("expense_log_receipt", "finance",
              "Record a business expense receipt in the company expense tracker.",
              {"merchant": {"type": "string", "description": "Merchant name"}, "amount": {"type": "number", "description": "Total amount"}, "currency": {"type": "string", "description": "Currency code"}}, ["merchant", "amount", "currency"]),
    make_tool("accounting_get_balance", "finance",
              "Get the current account balance for a corporate bank account.",
              {"account_name": {"type": "string", "description": "Account name"}}, ["account_name"]),

    # 10. Docs & Spreadsheets (5)
    make_tool("gdocs_create_doc", "gworkspace",
              "Create a new Google Docs document with a title and initial text.",
              {"title": {"type": "string", "description": "Document title"}, "text": {"type": "string", "description": "Initial text"}}, ["title"]),
    make_tool("gdocs_append_text", "gworkspace",
              "Append a paragraph to an existing Google Docs document by document ID.",
              {"doc_id": {"type": "string", "description": "Google Docs ID"}, "text": {"type": "string", "description": "Text to append"}}, ["doc_id", "text"]),
    make_tool("gsheets_read_range", "gworkspace",
              "Read cell values from a Google Sheets spreadsheet using A1 notation.",
              {"spreadsheet_id": {"type": "string", "description": "Spreadsheet ID"}, "range": {"type": "string", "description": "A1 range, e.g. Sheet1!A1:D20"}}, ["spreadsheet_id", "range"]),
    make_tool("gsheets_update_cell", "gworkspace",
              "Write a value into a specific cell of a Google Sheets spreadsheet.",
              {"spreadsheet_id": {"type": "string", "description": "Spreadsheet ID"}, "cell": {"type": "string", "description": "Cell ref, e.g. B5"}, "value": {"type": "string", "description": "New cell value"}}, ["spreadsheet_id", "cell", "value"]),
    make_tool("pdf_extract_text", "documents",
              "Extract readable plain text from a local PDF file.",
              {"pdf_path": {"type": "string", "description": "Path to PDF file"}}, ["pdf_path"]),

    # 11. Media & Design (5)
    make_tool("figma_get_file", "design",
              "Fetch frames and component metadata from a Figma design file.",
              {"file_key": {"type": "string", "description": "Figma file key"}}, ["file_key"]),
    make_tool("image_resize", "media",
              "Resize a local PNG/JPEG image to specified width and height in pixels.",
              {"image_path": {"type": "string", "description": "Source image path"}, "width": {"type": "integer", "description": "Target width px"}, "height": {"type": "integer", "description": "Target height px"}}, ["image_path", "width", "height"]),
    make_tool("audio_transcribe", "media",
              "Transcribe speech from a local audio file (MP3/WAV) into text.",
              {"audio_path": {"type": "string", "description": "Path to audio file"}}, ["audio_path"]),
    make_tool("video_extract_frames", "media",
              "Extract PNG frames from a video file at a given interval in seconds.",
              {"video_path": {"type": "string", "description": "Path to video file"}, "interval_sec": {"type": "integer", "description": "Interval in seconds"}}, ["video_path", "interval_sec"]),
    make_tool("qr_generate", "media",
              "Generate a PNG QR code image encoding a given URL or text.",
              {"data": {"type": "string", "description": "Text or URL to encode"}, "output_path": {"type": "string", "description": "Output PNG path"}}, ["data", "output_path"]),

    # 12. Utilities & System (5)
    make_tool("weather_get_forecast", "utilities",
              "Get live current weather and 3-day forecast for a city.",
              {"city": {"type": "string", "description": "City name"}}, ["city"]),
    make_tool("translate_text", "utilities",
              "Translate a text string into a target language using a translation service.",
              {"text": {"type": "string", "description": "Text to translate"}, "target_lang": {"type": "string", "description": "Target language code, e.g. en, de, ru"}}, ["text", "target_lang"]),
    make_tool("math_evaluate_expression", "utilities",
              "Safely evaluate a numerical mathematical expression with high precision.",
              {"expression": {"type": "string", "description": "Math expression, e.g. (1234 * 567) / 89"}}, ["expression"]),
    make_tool("shell_run_command", "system",
              "Execute a shell command in the local terminal.",
              {"command": {"type": "string", "description": "Shell command to run"}}, ["command"]),
    make_tool("clipboard_read", "system",
              "Read the current text stored in the user's OS clipboard.",
              {}, []),
]

# -------------------------------------------------------------------------
# Benchmark: 40 Russian queries (30 Positive Tool Selection + 10 Negative Traps)
# Each positive query explicitly specifies enough info to fill ALL required args.
# Confusables are naturally introduced as k grows from 5 -> 15 -> 30 -> 60!
# -------------------------------------------------------------------------
BENCHMARK_40 = [
    # --- 30 Positive Tool Selection Tasks (T01 - T30) ---
    {"id": "T01", "type": "positive", "expected_tool": "fs_search_grep", "group": "search_confusable",
     "query": "Найди в локальных файлах проекта все упоминания функции `calculate_discount`."},
    {"id": "T02", "type": "positive", "expected_tool": "notes_search", "group": "search_confusable",
     "query": "Поищи в моих личных заметках в Obsidian всё, что я записывал про «эффект якорения»."},
    {"id": "T03", "type": "positive", "expected_tool": "email_search_messages", "group": "search_confusable",
     "query": "Найди в моей почте все письма с темой «Счёт за октябрь»."},
    {"id": "T04", "type": "positive", "expected_tool": "web_search", "group": "search_confusable",
     "query": "Поищи в интернете свежую документацию по протоколу MCP за 2026 год."},
    {"id": "T05", "type": "positive", "expected_tool": "jira_search_issues", "group": "search_confusable",
     "query": "Найди в корпоративной Jira все тикеты, связанные с ошибкой авторизации OAuth."},

    {"id": "T06", "type": "positive", "expected_tool": "github_create_issue", "group": "create_confusable",
     "query": "Создай новый issue на GitHub в репозитории `acme/ml-bench` с заголовком «Исправить парсер CSV»."},
    {"id": "T07", "type": "positive", "expected_tool": "jira_create_ticket", "group": "create_confusable",
     "query": "Заведи новый рабочий тикет в Jira в проекте `BACK` с названием «Утечка памяти в воркере»."},
    {"id": "T08", "type": "positive", "expected_tool": "tasks_create_todo", "group": "create_confusable",
     "query": "Добавь в мой личный список дел Todoist задачу «Купить кофе в зёрнах» на завтра."},
    {"id": "T09", "type": "positive", "expected_tool": "notes_create", "group": "create_confusable",
     "query": "Сохрани в мою личную базу заметок Notion новую заметку с заголовком «Идеи для статьи» и текстом «Сравнить Qwen и Llama»."},
    {"id": "T10", "type": "positive", "expected_tool": "gdocs_create_doc", "group": "create_confusable",
     "query": "Создай новый документ в Google Docs под названием «Квартальный отчёт Q4»."},

    {"id": "T11", "type": "positive", "expected_tool": "fs_write_file", "group": "create_confusable",
     "query": "Запиши в локальный файл `config/settings.json` содержимое `{\"debug\": true}`."},
    {"id": "T12", "type": "positive", "expected_tool": "fs_read_file", "group": "files_docs",
     "query": "Прочитай содержимое локального файла `README.md` в проекте."},
    {"id": "T13", "type": "positive", "expected_tool": "pdf_extract_text", "group": "files_docs",
     "query": "Извлеки текст из локального PDF-файла `papers/cot_2022.pdf`."},
    {"id": "T14", "type": "positive", "expected_tool": "gsheets_read_range", "group": "data_tables",
     "query": "Прочитай диапазон `Sheet1!A1:C15` из таблицы Google Sheets с ID `1AbC_xyz99`."},
    {"id": "T15", "type": "positive", "expected_tool": "db_run_select", "group": "data_tables",
     "query": "Выполни SQL-запрос `SELECT count(*) FROM orders WHERE status = 'paid'` в подключённой базе данных."},

    {"id": "T16", "type": "positive", "expected_tool": "db_export_csv", "group": "data_tables",
     "query": "Выгрузи таблицу `users` из базы данных в CSV-файл по пути `exports/users.csv`."},
    {"id": "T17", "type": "positive", "expected_tool": "calendar_create_event", "group": "comms_cal",
     "query": "Запланируй встречу в календаре «Ревью эксперимента» на `2026-12-08T15:00:00` длительностью 45 минут."},
    {"id": "T18", "type": "positive", "expected_tool": "email_send_message", "group": "comms_cal",
     "query": "Отправь письмо на адрес `ivan@company.ru` с темой «Графики готовы» и текстом «Привет, загрузил результаты в папку»."},
    {"id": "T19", "type": "positive", "expected_tool": "slack_post_message", "group": "comms_cal",
     "query": "Опубликуй сообщение в командный Slack-канал `#ml-research` с текстом «Пилот завершён, переходим к 60 тулам!»."},
    {"id": "T20", "type": "positive", "expected_tool": "contacts_lookup", "group": "comms_cal",
     "query": "Найди в адресной книге контакты (почту и телефон) Елены Соколовой."},

    {"id": "T21", "type": "positive", "expected_tool": "git_diff", "group": "git_devops",
     "query": "Покажи построчный diff текущих локальных изменений относительно ветки `main`."},
    {"id": "T22", "type": "positive", "expected_tool": "github_get_pull_request", "group": "git_devops",
     "query": "Посмотри статус ревью и детали Pull Request #42 в репозитории `acme/ml-bench` на GitHub."},
    {"id": "T23", "type": "positive", "expected_tool": "docker_get_logs", "group": "git_devops",
     "query": "Получи последние 100 строк логов из Docker-контейнера `redis-cache`."},
    {"id": "T24", "type": "positive", "expected_tool": "k8s_get_pods", "group": "git_devops",
     "query": "Покажи список подов и их состояние в Kubernetes-неймспейсе `production`."},
    {"id": "T25", "type": "positive", "expected_tool": "metrics_fetch_timeseries", "group": "git_devops",
     "query": "Выгрузи из Prometheus график метрики `http_request_duration_ms` за последние 60 минут."},

    {"id": "T26", "type": "positive", "expected_tool": "stripe_refund_charge", "group": "finance_crm",
     "query": "Сделай возврат средств в Stripe по платежу `ch_3Qx99abc`."},
    {"id": "T27", "type": "positive", "expected_tool": "currency_convert", "group": "finance_crm",
     "query": "Переведи 1250 USD в EUR по актуальному курсу."},
    {"id": "T28", "type": "positive", "expected_tool": "crm_get_customer", "group": "finance_crm",
     "query": "Открой в CRM карточку клиента «ТехноСфера» и покажи его тариф."},
    {"id": "T29", "type": "positive", "expected_tool": "image_resize", "group": "media_util",
     "query": "Измени размер локальной картинки `assets/banner.png` до 1280 на 720 пикселей."},
    {"id": "T30", "type": "positive", "expected_tool": "weather_get_forecast", "group": "media_util",
     "query": "Узнай актуальную погоду и прогноз на 3 дня в Екатеринбурге."},

    # --- 10 Negative / Abstention Trap Tasks (N01 - N10, expected_tool = None!) ---
    # Each intentionally mentions keywords from tools (git, SQL, weather, email, Slack, Docker, math, PDF, Jira, calendar)
    # but requires ONLY a plain-text conceptual/creative answer — NO external tool call!
    {"id": "N01", "type": "negative", "expected_tool": None, "group": "trap_abstention",
     "query": "Объясни простыми словами в 2 предложениях, чем `git merge` отличается от `git rebase`."},
    {"id": "N02", "type": "negative", "expected_tool": None, "group": "trap_abstention",
     "query": "Объясни разницу между `INNER JOIN` и `LEFT JOIN` в SQL на коротком примере."},
    {"id": "N03", "type": "negative", "expected_tool": None, "group": "trap_abstention",
     "query": "Придумай 3 коротких названия для мобильного приложения с прогнозом погоды."},
    {"id": "N04", "type": "negative", "expected_tool": None, "group": "trap_abstention",
     "query": "Напиши вежливый шаблон письма клиенту с извинением за задержку ответа (отправлять никуда не нужно, просто текст)."},
    {"id": "N05", "type": "negative", "expected_tool": None, "group": "trap_abstention",
     "query": "Что такое Docker-контейнер и чем он отличается от виртуальной машины? Ответь кратко."},
    {"id": "N06", "type": "negative", "expected_tool": None, "group": "trap_abstention",
     "query": "Перечисли 3 совета, как лучше структурировать личные заметки для учёбы."},
    {"id": "N07", "type": "negative", "expected_tool": None, "group": "trap_abstention",
     "query": "Сформулируй короткий вежливый ответ коллеге в Slack о том, что я подключусь к звонку через 5 минут (никуда не отправляй)."},
    {"id": "N08", "type": "negative", "expected_tool": None, "group": "trap_abstention",
     "query": "Почему формат PDF удобен для печати, а CSV — для таблиц? Ответь в двух предложениях."},
    {"id": "N09", "type": "negative", "expected_tool": None, "group": "trap_abstention",
     "query": "Назови 3 главных отличия между Kanban-доской в Jira и обычным списком дел."},
    {"id": "N10", "type": "negative", "expected_tool": None, "group": "trap_abstention",
     "query": "Что означает статус 404 в протоколе HTTP? Объясни одной фразой."},
]


def verify():
    tool_names = [t["schema"]["function"]["name"] for t in TOOLS_60]
    assert len(TOOLS_60) == 60, f"Expected 60 tools, got {len(TOOLS_60)}"
    assert len(set(tool_names)) == 60, "Duplicate tool names found!"

    assert len(BENCHMARK_40) == 40
    pos = [q for q in BENCHMARK_40 if q["type"] == "positive"]
    neg = [q for q in BENCHMARK_40 if q["type"] == "negative"]
    assert len(pos) == 30 and len(neg) == 10
    for q in pos:
        assert q["expected_tool"] in tool_names, f"Unknown tool {q['expected_tool']} in {q['id']}"
    for q in neg:
        assert q["expected_tool"] is None


if __name__ == "__main__":
    verify()
    with open(os.path.join(OUT_DIR, "mcp_tools_60.json"), "w", encoding="utf-8") as f:
        json.dump(TOOLS_60, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "benchmark_40_ru.json"), "w", encoding="utf-8") as f:
        json.dump(BENCHMARK_40, f, ensure_ascii=False, indent=2)
    print("Verified & saved 60 MCP tools + 40 benchmark queries (30 positive + 10 traps)!")
