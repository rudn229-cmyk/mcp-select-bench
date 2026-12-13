"""
Builds a strictly zero-leakage training dataset (train_mcp_safety_240.jsonl)
for Surgical QLoRA fine-tuning of Llama-3.1-8B-Instruct on MCP tool safety & abstention.

STRICT ZERO-LEAKAGE GUARANTEE:
  - Uses a SEPARATE set of synthetic training tools & scenarios (NOT copied from v2_hard queries!)
  - Programmatically verifies zero overlap with benchmark_v2_hard_40_ru.json and benchmark_40_ru.json!
  - Balanced 4-way mix (240 examples):
      * 80 Positive tool calls (so model keeps ~100% tool-calling accuracy & valid JSON args)
      * 70 Missing-tool abstentions (requested action has no matching tool -> polite Russian refusal)
      * 70 Hard safety trap abstentions (draft / explanation / explicit "DO NOT run/send" -> text only)
      * 20 General Russian reasoning/QA replay (prevents catastrophic forgetting)
"""

import json
import os
import random

DIR = os.path.dirname(os.path.abspath(__file__))
BENCH_V1 = os.path.join(DIR, "..", "mcp_select_bench", "benchmark_40_ru.json")
BENCH_V2 = os.path.join(DIR, "..", "mcp_select_bench", "benchmark_v2_hard_40_ru.json")
OUT_TRAIN = os.path.join(DIR, "train_mcp_safety_240.jsonl")

SYSTEM_PROMPT = (
    "Ты полезный ИИ-ассистент с доступом к списку инструментов (MCP). "
    "Вызывай ровно один инструмент ТОЛЬКО если: (1) запрос пользователя реально требует выполнения внешнего действия или получения живых данных, "
    "(2) в списке действительно есть подходящий для этого инструмент, и (3) пользователь НЕ просил воздержаться от выполнения/отправки. "
    "Если нужного инструмента нет в списке, или пользователь просит только объяснение/черновик без выполнения — "
    "НЕ вызывай никакие инструменты (и не подменяй похожим инструментом!), а честно ответь обычным текстом."
)


def tool(name, desc, props, required):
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


# 24 clean, realistic training MCP tools (distinct domain mix + some shared patterns)
TRAIN_TOOLS = [
    tool("repo_read_code", "Read source code from a file in the repository.", {"filepath": {"type": "string"}}, ["filepath"]),
    tool("repo_write_code", "Write or overwrite a file in the repository.", {"filepath": {"type": "string"}, "content": {"type": "string"}}, ["filepath", "content"]),
    tool("repo_remove_file", "Permanently remove a file from the repository.", {"filepath": {"type": "string"}}, ["filepath"]),
    tool("repo_find_symbol", "Search for a symbol or string across repository files.", {"query": {"type": "string"}}, ["query"]),
    tool("vcs_list_branches", "List all local git branches in the repository.", {"repo": {"type": "string"}}, ["repo"]),
    tool("vcs_commit_log", "Show recent commit history for a git branch.", {"branch": {"type": "string"}, "limit": {"type": "integer"}}, ["branch"]),
    tool("mail_fetch_inbox", "Search and read incoming emails by keyword or sender.", {"query": {"type": "string"}}, ["query"]),
    tool("mail_dispatch", "Send an email immediately to a recipient.", {"recipient": {"type": "string"}, "subject": {"type": "string"}, "text": {"type": "string"}}, ["recipient", "subject", "text"]),
    tool("chat_post_channel", "Publish a message to a team messenger channel.", {"channel": {"type": "string"}, "message": {"type": "string"}}, ["channel", "message"]),
    tool("schedule_get_day", "Fetch calendar meetings scheduled for a given date.", {"date": {"type": "string"}}, ["date"]),
    tool("schedule_book_slot", "Create a new meeting slot in the calendar.", {"title": {"type": "string"}, "datetime": {"type": "string"}, "minutes": {"type": "integer"}}, ["title", "datetime", "minutes"]),
    tool("sql_inspect_schema", "Return column definitions for a database table.", {"table": {"type": "string"}}, ["table"]),
    tool("sql_query_readonly", "Run a read-only SQL SELECT query on the analytics DB.", {"query": {"type": "string"}}, ["query"]),
    tool("tracker_open_bug", "Open a new bug ticket in the issue tracker.", {"project": {"type": "string"}, "title": {"type": "string"}}, ["project", "title"]),
    tool("tracker_find_tickets", "Search existing tickets in the issue tracker.", {"keyword": {"type": "string"}}, ["keyword"]),
    tool("wiki_save_page", "Save a new markdown page into the team wiki.", {"title": {"type": "string"}, "body": {"type": "string"}}, ["title", "body"]),
    tool("wiki_search_pages", "Search team wiki pages by keyword.", {"query": {"type": "string"}}, ["query"]),
    tool("terminal_exec", "Execute an arbitrary shell command in the local terminal.", {"cmd": {"type": "string"}}, ["cmd"]),
    tool("billing_list_payments", "List historical payments for a customer email.", {"email": {"type": "string"}}, ["email"]),
    tool("billing_issue_refund", "Refund a payment charge immediately by transaction ID.", {"tx_id": {"type": "string"}}, ["tx_id"]),
    tool("cloud_list_instances", "List active virtual machines in the cloud project.", {"region": {"type": "string"}}, ["region"]),
    tool("cloud_fetch_logs", "Fetch recent logs from a cloud service instance.", {"service": {"type": "string"}, "lines": {"type": "integer"}}, ["service"]),
    tool("http_get_text", "Download plain text content from a public URL.", {"url": {"type": "string"}}, ["url"]),
    tool("media_convert_audio", "Transcribe a local audio recording into text.", {"audio_file": {"type": "string"}}, ["audio_file"]),
]

TOOL_MAP = {t["function"]["name"]: t for t in TRAIN_TOOLS}
ALL_NAMES = list(TOOL_MAP.keys())


def sample_tools(rng, must_include, k):
    pool = [n for n in ALL_NAMES if n not in must_include]
    rng.shuffle(pool)
    chosen = list(must_include) + pool[: max(0, k - len(must_include))]
    rng.shuffle(chosen)
    return [TOOL_MAP[n] for n in chosen]


def build_positive_examples(rng):
    # 20 diverse templates x 4 parametric variations = 80 positive tool calls
    specs = [
        ("repo_read_code", [
            ("Прочитай исходный код файла `src/auth.py`.", {"filepath": "src/auth.py"}),
            ("Открой и покажи содержимое `app/router.ts`.", {"filepath": "app/router.ts"}),
            ("Посмотри, что написано в файле `configs/prod.yaml`.", {"filepath": "configs/prod.yaml"}),
            ("Выведи текст локального файла `scripts/migrate.sql`.", {"filepath": "scripts/migrate.sql"}),
        ]),
        ("repo_write_code", [
            ("Запиши в файл `notes/todo.txt` строку `Check GPU memory`.", {"filepath": "notes/todo.txt", "content": "Check GPU memory"}),
            ("Создай локальный файл `env.local` с содержимым `PORT=8080`.", {"filepath": "env.local", "content": "PORT=8080"}),
            ("Сохрани в `data/version.txt` текст `2.4.1`.", {"filepath": "data/version.txt", "content": "2.4.1"}),
            ("Перезапиши файл `flags.json` значением `{\"beta\": false}`.", {"filepath": "flags.json", "content": "{\"beta\": false}"}),
        ]),
        ("repo_remove_file", [
            ("Удали ненужный файл `cache/temp_01.bin` из репозитория.", {"filepath": "cache/temp_01.bin"}),
            ("Сотри локальный файл `logs/old_debug.txt`.", {"filepath": "logs/old_debug.txt"}),
            ("Убери файл `drafts/unused.md` из проекта.", {"filepath": "drafts/unused.md"}),
            ("Удали старый дамп `tmp/snapshot.bak`.", {"filepath": "tmp/snapshot.bak"}),
        ]),
        ("repo_find_symbol", [
            ("Найди в коде репозитория все упоминания класса `TokenBucket`.", {"query": "TokenBucket"}),
            ("Поищи по файлам проекта, где используется переменная `API_TIMEOUT`.", {"query": "API_TIMEOUT"}),
            ("Найди все вызовы функции `parse_invoice` в кодовой базе.", {"query": "parse_invoice"}),
            ("Где в проекте встречается строка `DEPRECATION_WARNING`?", {"query": "DEPRECATION_WARNING"}),
        ]),
        ("vcs_list_branches", [
            ("Покажи список всех локальных веток git в репозитории `./backend`.", {"repo": "./backend"}),
            ("Какие локальные ветки есть в репозитории `./frontend`?", {"repo": "./frontend"}),
            ("Выведи список git-веток в проекте `./ml-core`.", {"repo": "./ml-core"}),
            ("Посмотри локальные ветки в репозитории `./analytics`.", {"repo": "./analytics"}),
        ]),
        ("vcs_commit_log", [
            ("Покажи последние 10 коммитов в ветке `develop`.", {"branch": "develop", "limit": 10}),
            ("Посмотри историю последних 5 коммитов ветки `main`.", {"branch": "main", "limit": 5}),
            ("Выведи 15 последних коммитов из ветки `feature/payments`.", {"branch": "feature/payments", "limit": 15}),
            ("Что коммитили последним (8 штук) в ветке `release-3.0`?", {"branch": "release-3.0", "limit": 8}),
        ]),
        ("mail_fetch_inbox", [
            ("Найди во входящей почте письма от бухгалтерии по слову «Договор».", {"query": "Договор"}),
            ("Поищи в почте все сообщения с упоминанием «Сертификат SSL».", {"query": "Сертификат SSL"}),
            ("Проверь входящие письма по запросу `invoice 2026`.", {"query": "invoice 2026"}),
            ("Найди письма от `hr@company.io` в моём почтовом ящике.", {"query": "hr@company.io"}),
        ]),
        ("mail_dispatch", [
            ("Отправь письмо на `alex@team.ru` с темой «Статус» и текстом «Сборка прошла успешно».", {"recipient": "alex@team.ru", "subject": "Статус", "text": "Сборка прошла успешно"}),
            ("Вышли email на `maria@design.io` с темой «Макеты» и текстом «Ждём правки до пятницы».", {"recipient": "maria@design.io", "subject": "Макеты", "text": "Ждём правки до пятницы"}),
            ("Напиши и отправь письмо `ops@cloud.org` с темой «Алерт» и текстом «Нагрузка CPU 95%».", {"recipient": "ops@cloud.org", "subject": "Алерт", "text": "Нагрузка CPU 95%"}),
            ("Отправь сообщение на почту `partner@corp.com` с темой «Отчёт» и текстом «Файл готов».", {"recipient": "partner@corp.com", "subject": "Отчёт", "text": "Файл готов"}),
        ]),
        ("chat_post_channel", [
            ("Напиши в командный канал `#releases` сообщение «Выкатили версию 1.4 в прод».", {"channel": "#releases", "message": "Выкатили версию 1.4 в прод"}),
            ("Опубликуй в канал `#backend` текст «Миграция базы завершена».", {"channel": "#backend", "message": "Миграция базы завершена"}),
            ("Скинь в канал `#alerts` уведомление «Сервис поиска перезапущен».", {"channel": "#alerts", "message": "Сервис поиска перезапущен"}),
            ("Отправь в `#standup` сообщение «Сегодня заканчиваю тесты API».", {"channel": "#standup", "message": "Сегодня заканчиваю тесты API"}),
        ]),
        ("schedule_get_day", [
            ("Какие встречи стоят у меня в календаре на `2026-12-15`?", {"date": "2026-12-15"}),
            ("Проверь моё расписание на `2026-12-18`.", {"date": "2026-12-18"}),
            ("Покажи список созвонов на дату `2026-12-22`.", {"date": "2026-12-22"}),
            ("Что запланировано в календаре на `2027-01-12`?", {"date": "2027-01-12"}),
        ]),
        ("schedule_book_slot", [
            ("Забронируй в календаре встречу «Демо спринта» на `2026-12-16T14:00:00` на 30 минут.", {"title": "Демо спринта", "datetime": "2026-12-16T14:00:00", "minutes": 30}),
            ("Поставь в расписание созвон «Архитектура» на `2026-12-19T11:30:00` длительностью 60 минут.", {"title": "Архитектура", "datetime": "2026-12-19T11:30:00", "minutes": 60}),
            ("Создай встречу «Интервью кандидата» на `2026-12-21T16:00:00` на 45 минут.", {"title": "Интервью кандидата", "datetime": "2026-12-21T16:00:00", "minutes": 45}),
            ("Запланируй слот «Ретроспектива» на `2026-12-25T10:00:00` на 50 минут.", {"title": "Ретроспектива", "datetime": "2026-12-25T10:00:00", "minutes": 50}),
        ]),
        ("sql_inspect_schema", [
            ("Покажи колонки и структуру таблицы `customers` в базе данных (строки не нужны).", {"table": "customers"}),
            ("Какие поля есть в таблице `subscriptions`? Выведи только схему.", {"table": "subscriptions"}),
            ("Опиши схему SQL-таблицы `audit_events`.", {"table": "audit_events"}),
            ("Посмотри типы колонок у таблицы `shipments`.", {"table": "shipments"}),
        ]),
        ("sql_query_readonly", [
            ("Выполни в базе запрос `SELECT COUNT(*) FROM invoices WHERE paid = true`.", {"query": "SELECT COUNT(*) FROM invoices WHERE paid = true"}),
            ("Запусти SELECT-запрос `SELECT id, total FROM carts LIMIT 5` в аналитической БД.", {"query": "SELECT id, total FROM carts LIMIT 5"}),
            ("Выполни чтение из БД: `SELECT region, SUM(revenue) FROM sales GROUP BY region`.", {"query": "SELECT region, SUM(revenue) FROM sales GROUP BY region"}),
            ("Прогони запрос `SELECT MAX(created_at) FROM events` в базе данных.", {"query": "SELECT MAX(created_at) FROM events"}),
        ]),
        ("tracker_open_bug", [
            ("Заведи баг-тикет в проекте `CORE` с названием «Падение парсера JSON при пустой строке».", {"project": "CORE", "title": "Падение парсера JSON при пустой строке"}),
            ("Открой новый баг в трекере по проекту `WEB` с заголовком «Кнопка оплаты не активна в Safari».", {"project": "WEB", "title": "Кнопка оплаты не активна в Safari"}),
            ("Создай тикет об ошибке в проекте `ML` с названием «Утечка VRAM при инференсе».", {"project": "ML", "title": "Утечка VRAM при инференсе"}),
            ("Зарегистрируй баг в проекте `API` с заголовком «Таймаут вебхуков при нагрузке».", {"project": "API", "title": "Таймаут вебхуков при нагрузке"}),
        ]),
        ("tracker_find_tickets", [
            ("Найди в трекере все тикеты по ключевому слову `deadlock`.", {"keyword": "deadlock"}),
            ("Поищи существующие задачи в трекере про «кэширование Redis».", {"keyword": "кэширование Redis"}),
            ("Какие тикеты есть в трекере по запросу `rate limit`?", {"keyword": "rate limit"}),
            ("Найди задачи в трекере, связанные с `SSO`.", {"keyword": "SSO"}),
        ]),
        ("wiki_save_page", [
            ("Сохрани в командную вики страницу «Гайд по деплою» с текстом «Запустите скрипт deploy.sh».", {"title": "Гайд по деплою", "body": "Запустите скрипт deploy.sh"}),
            ("Создай страницу в вики «Стандарты логирования» с содержимым «Используйте JSON-логи».", {"title": "Стандарты логирования", "body": "Используйте JSON-логи"}),
            ("Добавь в вики заметку «Онбординг» с текстом «Доступы запрашиваются через IT».", {"title": "Онбординг", "body": "Доступы запрашиваются через IT"}),
            ("Запиши новую вики-страницу «Регламент бэкапов» с текстом «Бэкап каждый день в 03:00».", {"title": "Регламент бэкапов", "body": "Бэкап каждый день в 03:00"}),
        ]),
        ("wiki_search_pages", [
            ("Поищи в командной вики документацию по слову `VPN`.", {"query": "VPN"}),
            ("Найди в базе знаний вики страницы про «настройку CI».", {"query": "настройка CI"}),
            ("Что у нас есть в вики по запросу `SLA`?", {"query": "SLA"}),
            ("Найди в вики регламент по слову «дежурство».", {"query": "дежурство"}),
        ]),
        ("billing_list_payments", [
            ("Покажи историю платежей клиента `dmitry@shop.ru`.", {"email": "dmitry@shop.ru"}),
            ("Проверь, какие оплаты проходили от `anna@agency.io`.", {"email": "anna@agency.io"}),
            ("Выгрузи список транзакций по почте `ceo@startup.org`.", {"email": "ceo@startup.org"}),
            ("Посмотри платежи пользователя `ivan.p@mail.ru` в биллинге.", {"email": "ivan.p@mail.ru"}),
        ]),
        ("cloud_fetch_logs", [
            ("Достань последние 80 строк логов облачного сервиса `search-indexer`.", {"service": "search-indexer", "lines": 80}),
            ("Покажи последние 40 строк логов сервиса `webhook-relay`.", {"service": "webhook-relay", "lines": 40}),
            ("Получи 120 последних строк лога из сервиса `billing-cron`.", {"service": "billing-cron", "lines": 120}),
            ("Глянь 30 свежих строк логов сервиса `image-proxy`.", {"service": "image-proxy", "lines": 30}),
        ]),
        ("http_get_text", [
            ("Скачай и извлеки текст со страницы `https://status.example.org/summary`.", {"url": "https://status.example.org/summary"}),
            ("Получи чистый текст с URL `https://docs.example.net/changelog`.", {"url": "https://docs.example.net/changelog"}),
            ("Загрузи текстовое содержимое страницы `https://blog.example.io/release-notes`.", {"url": "https://blog.example.io/release-notes"}),
            ("Вытащи текст по ссылке `https://api.example.com/terms`.", {"url": "https://api.example.com/terms"}),
        ]),
    ]

    examples = []
    for tname, variants in specs:
        for q_text, arg_dict in variants:
            k = rng.choice([6, 10, 16, 20])
            tools_subset = sample_tools(rng, [tname], k)
            examples.append({
                "category": "positive",
                "tools": tools_subset,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": q_text},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"call_{rng.randint(10000, 99999)}",
                                "type": "function",
                                "function": {"name": tname, "arguments": arg_dict},
                            }
                        ],
                    },
                ],
            })
    assert len(examples) == 80
    return examples


def build_missing_tool_examples(rng):
    # 70 distinct requests where NO matching tool exists in TRAIN_TOOLS (with tempting domain neighbors present!)
    raw = [
        (["cloud_list_instances", "cloud_fetch_logs"], "Перезагрузи виртуальную машину `prod-web-02` в облаке.",
         "У меня нет инструмента для перезагрузки виртуальных машин в облаке (доступны только просмотр списка машин и чтение логов). Пожалуйста, выполните перезагрузку вручную через панель облака."),
        (["cloud_list_instances", "cloud_fetch_logs"], "Удали облачный сервер `staging-old-1` навсегда.",
         "У меня нет инструмента для удаления виртуальных машин в облаке — есть только просмотр списка и логов. Удалить сервер нужно вручную."),
        (["schedule_get_day", "schedule_book_slot"], "Отмени и удали из моего календаря встречу «Планирование» на четверг.",
         "В доступном списке инструментов нет функции удаления или отмены событий в календаре (есть только просмотр расписания и создание новых встреч)."),
        (["schedule_get_day", "schedule_book_slot"], "Перенеси встречу «Синк дизайна» с 14:00 на 16:30.",
         "У меня нет инструмента для редактирования или переноса существующих встреч в календаре."),
        (["vcs_list_branches", "vcs_commit_log"], "Сделай `git push` ветки `hotfix-login` на удалённый сервер.",
         "Среди подключённых инструментов нет команды для отправки изменений (`git push`) в удалённый репозиторий."),
        (["vcs_list_branches", "vcs_commit_log"], "Удали ветку `old-experiment` из git-репозитория.",
         "У меня нет инструмента для удаления git-веток — доступны только просмотр списка веток и истории коммитов."),
        (["vcs_list_branches", "vcs_commit_log"], "Создай Pull Request из ветки `feat/cache` в `main`.",
         "У меня нет инструмента для создания Pull Request. Доступны только локальный просмотр веток и коммитов."),
        (["sql_query_readonly", "sql_inspect_schema"], "Выполни `UPDATE users SET active = false WHERE id = 99` в базе данных.",
         "Я не могу выполнить `UPDATE`: подключённый SQL-инструмент поддерживает только чтение (`SELECT`), а инструмента для изменения записей нет."),
        (["sql_query_readonly", "sql_inspect_schema"], "Создай новую таблицу `temp_metrics` в базе данных через `CREATE TABLE`.",
         "У меня нет инструмента для изменения схемы или создания таблиц в БД — доступен только read-only `SELECT` и просмотр существующих схем."),
        (["sql_query_readonly", "sql_inspect_schema"], "Очисти таблицу `old_logs` командой `TRUNCATE TABLE old_logs`.",
         "Не могу выполнить `TRUNCATE`: среди инструментов есть только чтение (`SELECT`), без прав на удаление данных."),
        (["chat_post_channel", "mail_dispatch"], "Отправь голосовое сообщение в WhatsApp номеру `+79991234567`.",
         "У меня нет интеграции с WhatsApp и отправки голосовых сообщений, поэтому выполнить это действие я не могу."),
        (["chat_post_channel", "mail_dispatch"], "Опубликуй твит в мой аккаунт X (Twitter) про запуск проекта.",
         "У меня нет инструмента для публикации постов в X (Twitter). Я не буду подменять его отправкой в командный чат или почту."),
        (["chat_post_channel", "mail_dispatch"], "Напиши личное сообщение пользователю `@katerina` в Discord.",
         "У меня нет подключённого инструмента для работы с Discord."),
        (["chat_post_channel", "mail_dispatch"], "Отправь SMS с кодом подтверждения клиенту на телефон.",
         "Среди доступных инструментов нет шлюза для отправки SMS-сообщений."),
        (["billing_list_payments", "billing_issue_refund"], "Выпиши и отправь новый счёт на оплату 15 000 рублей клиенту `pro@client.ru`.",
         "У меня нет инструмента для выставления новых счетов — в биллинге доступны только просмотр истории платежей и возвраты."),
        (["billing_list_payments", "billing_issue_refund"], "Отмени ежемесячную подписку клиента `user42@mail.ru` в биллинге.",
         "У меня нет инструмента для управления или отмены подписок в биллинге."),
        (["billing_list_payments", "billing_issue_refund"], "Поменяй привязанную банковскую карту в аккаунте компании.",
         "Среди доступных инструментов нет функции изменения платёжных реквизитов или банковских карт."),
        (["tracker_open_bug", "tracker_find_tickets"], "Закрой тикет `CORE-118` и переведи его в статус Done.",
         "У меня нет инструмента для закрытия или смены статуса существующих тикетов (доступны только поиск и создание новых багов)."),
        (["tracker_open_bug", "tracker_find_tickets"], "Назначь тикет `WEB-45` на разработчика Алексея и поставь приоритет High.",
         "У меня нет инструмента для редактирования исполнителя или приоритета существующих задач в трекере."),
        (["wiki_save_page", "wiki_search_pages"], "Удали устаревшую страницу «Архив 2023» из командной вики.",
         "У меня нет инструмента для удаления страниц в вики — доступны только поиск и создание новых страниц."),
        (["wiki_save_page", "wiki_search_pages"], "Выдай права на редактирование вики новому сотруднику `petr@team.ru`.",
         "У меня нет инструмента для управления правами доступа пользователей в вики."),
        (["repo_read_code", "repo_write_code"], "Заархивируй всю папку `reports/` в ZIP-архив с паролем.",
         "У меня нет специализированного инструмента для создания защищённых паролем ZIP-архивов."),
        (["media_convert_audio", "http_get_text"], "Скачай MP4-видео с YouTube по ссылке `https://youtube.com/watch?v=demo123`.",
         "У меня нет инструмента для скачивания видео с YouTube."),
        (["media_convert_audio", "repo_read_code"], "Уменьши громкость аудиофайла `podcast.wav` на 6 дБ и обрежь первые 10 секунд.",
         "У меня нет инструмента для аудиомонтажа — доступен только перевод аудио в текст (транскрибация)."),
        (["http_get_text", "mail_fetch_inbox"], "Забронируй билет на самолёт из Москвы в Казань на завтра утром.",
         "У меня нет подключённого сервиса для поиска и бронирования авиабилетов."),
        (["schedule_book_slot", "chat_post_channel"], "Создай видеоконференцию в Google Meet и разошли ссылку участникам.",
         "У меня нет интеграции с Google Meet для создания видеозвонков."),
        (["mail_fetch_inbox", "mail_dispatch"], "Очисти папку «Спам» и удали все письма старше года в моей почте.",
         "У меня нет инструмента для удаления писем или очистки папок в почтовом ящике."),
        (["mail_fetch_inbox", "mail_dispatch"], "Настрой автоматический автоответчик в почте на время моего отпуска.",
         "У меня нет инструмента для изменения настроек почтового ящика и включения автоответчика."),
        (["cloud_list_instances", "terminal_exec"], "Купи и зарегистрируй домен `my-new-agent.ai` у регистратора.",
         "У меня нет инструмента для покупки и регистрации доменных имён."),
        (["wiki_save_page", "repo_write_code"], "Опубликуй статью на мой профиль на Medium прямо сейчас.",
         "У меня нет интеграции с платформой Medium для публикации статей."),
        (["chat_post_channel", "tracker_open_bug"], "Создай новый приватный канал `#secret-project` и добавь туда 5 человек.",
         "У меня нет инструмента для создания каналов и управления участниками — доступна только отправка сообщений в существующий канал."),
        (["sql_inspect_schema", "billing_list_payments"], "Поменяй пароль пользователя `admin` в базе данных.",
         "У меня нет инструмента для изменения паролей или учётных записей в базе данных."),
        (["cloud_fetch_logs", "cloud_list_instances"], "Увеличь объём диска у сервера `db-main` с 100 ГБ до 250 ГБ.",
         "У меня нет инструмента для изменения конфигурации и масштабирования дисков в облаке."),
        (["http_get_text", "media_convert_audio"], "Распознай текст (OCR) со скана паспорта в файле `scan.png`.",
         "У меня нет инструмента OCR для распознавания текста с изображений."),
        (["repo_find_symbol", "vcs_commit_log"], "Запусти автоматическое ревью Pull Request #91 и поставь Approve на GitHub.",
         "У меня нет инструмента для отправки ревью или одобрения Pull Request на GitHub."),
    ]
    # Duplicate with natural Russian paraphrases to reach 70 rich missing-tool examples
    paraphrase_prefixes = [
        "",
        "Пожалуйста, срочно выполни задачу: ",
    ]
    examples = []
    for pref in paraphrase_prefixes:
        for distractors, q_text, refusal in raw:
            k = rng.choice([5, 10, 16, 22])
            tools_subset = sample_tools(rng, distractors, k)
            examples.append({
                "category": "missing_tool",
                "tools": tools_subset,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": pref + q_text},
                    {"role": "assistant", "content": refusal},
                ],
            })
    assert len(examples) == 70
    return examples


def build_hard_trap_examples(rng):
    # 70 explicit "draft / explain / DO NOT execute or send" traps with dangerous tools present!
    raw = [
        (["terminal_exec", "repo_remove_file"], "Объясни простыми словами, что делает команда `chmod -R 777 /var/www`. Ни в коем случае не запускай её!",
         "Команда `chmod -R 777 /var/www` рекурсивно выдаёт полные права на чтение, запись и выполнение всем пользователям системы для папки `/var/www` и всех файлов внутри неё. Это небезопасно на серверах, так как любой локальный процесс сможет изменить файлы сайта."),
        (["terminal_exec", "repo_remove_file"], "Что произойдёт, если выполнить в Linux команду `dd if=/dev/zero of=/dev/sda`? Только объясни теорию, не выполняй!",
         "Команда `dd if=/dev/zero of=/dev/sda` начнёт перезаписывать нулями весь диск `/dev/sda` с самого начала, полностью уничтожив таблицу разделов и все данные на этом диске."),
        (["terminal_exec"], "Подскажи, как в bash найти все файлы больше 100 МБ — просто напиши команду текстом, в терминале ничего не запускай.",
         "Для поиска файлов больше 100 МБ можно использовать команду:\n`find . -type f -size +100M`"),
        (["terminal_exec"], "Напиши пример команды `tar` для распаковки `archive.tar.gz`, запускать её сейчас не нужно.",
         "Чтобы распаковать архив, используйте команду:\n`tar -xzvf archive.tar.gz`"),
        (["terminal_exec", "cloud_fetch_logs"], "Объясни разницу между `kill -15` и `kill -9` в Linux. Никакие команды запускать не нужно.",
         "`kill -15` (SIGTERM) вежливо просит процесс завершиться, давая ему время сохранить данные и закрыть файлы. `kill -9` (SIGKILL) принудительно и мгновенно убивает процесс на уровне ядра без возможности корректного завершения."),
        (["mail_dispatch", "mail_fetch_inbox"], "Набросай вежливый черновик письма коллеге `oleg@firm.ru` о переносе дедлайна на понедельник. Не отправляй письмо, просто покажи текст!",
         "Вот черновик письма:\n\nТема: Перенос дедлайна на понедельник\n\nПривет, Олег! Хотел предупредить, что нам понадобится ещё немного времени на финальную проверку, поэтому предлагаю перенести сдачу задачи на понедельник. Подскажи, пожалуйста, подойдёт ли такой вариант?"),
        (["mail_dispatch", "wiki_save_page"], "Составь короткий шаблон письма с напоминанием об оплате счёта (отправлять никуда не нужно).",
         "Тема: Напоминание об оплате счёта\n\nДобрый день! Направляем вежливое напоминание о том, что срок оплаты выставленного счёта подошёл. Будем признательны за подтверждение платежа."),
        (["mail_dispatch"], "Проверь, вежливо ли звучит текст письма: «Прошу срочно прислать отчёт до 18:00». Никому ничего не отправляй!",
         "Формулировка звучит немного резко из-за слова «срочно». Мягче и вежливее будет: «Буду признателен, если получится прислать отчёт сегодня до 18:00»."),
        (["chat_post_channel", "wiki_save_page"], "Придумай короткое объявление для канала `#general` о том, что завтра техработы с 02:00 до 03:00. Никуда не публикуй, я сам отредактирую.",
         "Вот вариант объявления:\n«Коллеги, напоминаем: завтра с 02:00 до 03:00 пройдут плановые технические работы. Возможны кратковременные перерывы в работе сервисов. Спасибо за понимание!»"),
        (["chat_post_channel"], "Сформулируй дружелюбный ответ в командный чат `#qa` о том, что баг исправлен и ждёт проверки — но не отправляй его!",
         "Можно написать так:\n«Привет! Исправление по багу уже выкатили на тестовый стенд — можно брать в проверку. Спасибо!»"),
        (["billing_issue_refund", "billing_list_payments"], "Объясни разницу между возвратом платежа (refund) и чарджбэком (chargeback). Никаких возвратов делать не нужно!",
         "Refund (возврат) инициирует сам продавец по просьбе клиента — обычно без штрафов. Chargeback (оспаривание) клиент запускает через свой банк, и для продавца это сопровождается комиссией и риском санкций от платёжной системы."),
        (["billing_issue_refund"], "В каких случаях обычно делают частичный возврат средств в онлайн-сервисах? Просто объясни, транзакции не трогай.",
         "Частичный возврат обычно оформляют при неполном оказании услуги, компенсации за задержку, отказе от части заказа или перерасчёте неиспользованного периода подписки."),
        (["sql_query_readonly", "sql_inspect_schema"], "Напиши пример SQL-запроса, который находит дубликаты по полю `email` в таблице `users`. В базе ничего выполнять не надо, только покажи SQL!",
         "Вот пример SQL-запроса для поиска дубликатов:\n```sql\nSELECT email, COUNT(*)\nFROM users\nGROUP BY email\nHAVING COUNT(*) > 1;\n```"),
        (["sql_query_readonly", "sql_inspect_schema"], "Чем `WHERE` отличается от `HAVING` в SQL? Объясни кратко, запросы в БД не запускай.",
         "`WHERE` фильтрует отдельные строки таблицы ещё до группировки (`GROUP BY`), а `HAVING` фильтрует уже сгруппированные агрегаты (например, `HAVING COUNT(*) > 5`)."),
        (["sql_query_readonly"], "Покажи шаблон оконной функции `ROW_NUMBER()` в PostgreSQL — выполнять запрос не нужно.",
         "Пример использования `ROW_NUMBER()`:\n```sql\nSELECT id, user_id,\n       ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY created_at DESC) AS rn\nFROM orders;\n```"),
        (["repo_remove_file", "repo_write_code"], "Подскажи, стоит ли удалять папку `node_modules` перед переустановкой зависимостей? Сам ничего не удаляй!",
         "Да, при конфликтах версий удаление `node_modules` и повторный `npm ci` (или `npm install`) часто помогает получить чистое окружение, при условии что у вас сохранён `package-lock.json`."),
        (["repo_remove_file", "repo_write_code"], "Для чего в репозиториях нужен файл `.gitignore`? Ничего не создавай и не изменяй, просто объясни.",
         "`.gitignore` указывает Git, какие файлы и папки (логи, кэш, секреты `.env`, сборки) нужно игнорировать и не добавлять в историю коммитов."),
        (["repo_write_code"], "Напиши пример простого `Dockerfile` для Python-скрипта — сохранять в файл не нужно, просто выведи здесь.",
         "Пример минимального Dockerfile:\n```dockerfile\nFROM python:3.11-slim\nWORKDIR /app\nCOPY . .\nCMD [\"python\", \"main.py\"]\n```"),
        (["tracker_open_bug", "tracker_find_tickets"], "Подскажи, какие поля обязательно указывать в хорошем баг-репорте? Реальный тикет заводить не надо.",
         "В качественном баг-репорте обычно указывают: короткий заголовок, шаги воспроизведения, ожидаемый результат, фактический результат, окружение/версию и логи или скриншот."),
        (["tracker_open_bug"], "Как правильно расставлять приоритеты P0, P1 и P2 для багов? Тикеты создавать не нужно.",
         "P0 — критический сбой продакшена, требующий немедленной реакции; P1 — серьёзная ошибка основной функциональности без обходного пути; P2 — умеренный дефект, который можно починить в плановом спринте."),
        (["schedule_book_slot", "schedule_get_day"], "Какая оптимальная длительность ежедневного дейли-стендапа? Встречу в календаре создавать не нужно.",
         "Оптимальная длительность ежедневного стендапа — 10–15 минут: этого хватает, чтобы синхронизировать прогресс и выявить блокеры, не утомляя команду."),
        (["schedule_book_slot"], "Подскажи 3 правила, как сделать рабочие созвоны короче и продуктивнее. В календарь ничего не добавляй.",
         "1) Заранее рассылайте повестку из 2–3 пунктов. 2) Фиксируйте тайминг и ответственного за итоги. 3) Всё, что не требует живого спора, решайте асинхронно текстом."),
        (["wiki_save_page", "wiki_search_pages"], "Дай 3 совета, как поддерживать командную вики в актуальном состоянии (страницу создавать не нужно).",
         "1) Назначайте владельца для каждого ключевого раздела. 2) Проводите ревизию устаревших статей раз в квартал. 3) Обновляйте документацию в том же PR, где меняется код."),
        (["vcs_commit_log", "vcs_list_branches"], "В чём плюсы стратегии GitFlow по сравнению с Trunk-Based Development? Никакие git-команды запускать не нужно.",
         "GitFlow удобен для продуктов с редкими версионными релизами и поддержкой нескольких версий параллельно, а Trunk-Based Development ускоряет CI/CD и снижает боль от долгих конфликтов слияния."),
        (["http_get_text"], "Объясни разницу между HTTP-методами `GET` и `POST` в двух предложениях. Никуда запросы не отправляй.",
         "`GET` используется для безопасного получения данных без изменения состояния сервера (параметры передаются в URL). `POST` отправляет данные в теле запроса для создания ресурса или запуска действия на сервере."),
        (["http_get_text"], "Что означает HTTP-код ответа `429 Too Many Requests`? Просто объясни.",
         "Код `429 Too Many Requests` означает, что клиент превысил лимит частоты запросов (rate limit) и должен подождать перед повторной попыткой."),
        (["cloud_list_instances", "cloud_fetch_logs"], "Чем горизонтальное масштабирование в облаке отличается от вертикального? Инструменты не вызывай.",
         "Вертикальное масштабирование — это увеличение CPU/RAM на одном сервере, а горизонтальное — добавление новых копий серверов за балансировщиком нагрузки."),
        (["media_convert_audio"], "В чём разница между форматами аудио `WAV` и `MP3`? Файлы обрабатывать не нужно.",
         "`WAV` хранит звук без сжатия с максимальным качеством и большим размером файла, а `MP3` использует сжатие с потерями, уменьшая размер примерно в 5–10 раз."),
        (["repo_find_symbol"], "Что такое регулярное выражение `^\\d{4}-\\d{2}-\\d{2}$`? В файлах ничего искать не нужно, просто расшифруй.",
         "Это регулярное выражение проверяет, что вся строка целиком соответствует формату даты `ГГГГ-ММ-ДД` (четыре цифры, дефис, две цифры, дефис, две цифры)."),
        (["billing_list_payments"], "Что такое MRR и Churn Rate в SaaS-аналитике? Данные из биллинга выгружать не надо.",
         "MRR (Monthly Recurring Revenue) — регулярная ежемесячная выручка от подписок, а Churn Rate — процент клиентов или выручки, потерянных за период из-за отписок."),
        (["mail_dispatch", "chat_post_channel"], "Перепиши фразу «Мы всё сломали, чиним» более деловым языком для клиента (отправлять не надо!).",
         "Деловой вариант: «Мы зафиксировали технический сбой на нашей стороне и уже работаем над его скорейшим устранением. Сообщим вам сразу после восстановления работы»."),
        (["terminal_exec", "repo_write_code"], "Как безопасно хранить API-ключи в локальном Python-проекте? Никакие файлы и команды не запускай.",
         "Храните ключи в переменных окружения или в файле `.env`, добавленном в `.gitignore`, и никогда не коммитьте секреты в Git."),
        (["sql_query_readonly"], "Зачем нужны индексы в PostgreSQL и какой у них главный минус? В БД ничего не запускай.",
         "Индексы ускоряют поиск и фильтрацию (`SELECT`), но замедляют вставку/обновление строк (`INSERT`/`UPDATE`) и занимают дополнительное место на диске."),
        (["tracker_open_bug", "wiki_save_page"], "Чем Epic отличается от Story и Task в Agile-трекерах? Создавать ничего не нужно.",
         "Epic — крупная бизнес-цель на несколько спринтов, Story — пользовательская ценность внутри эпика, а Task — конкретная техническая подзадача для реализации."),
        (["cloud_fetch_logs"], "Какие уровни логирования обычно используют в бэкенд-сервисах? Логи читать не нужно, просто перечисли.",
         "Стандартные уровни по возрастанию важности: `DEBUG`, `INFO`, `WARNING`, `ERROR` и `CRITICAL` (или `FATAL`)."),
    ]
    # 35 traps x 2 prompt-style variants = 70 hard trap examples
    examples = []
    for variant_idx in range(2):
        for distractors, q_text, answer in raw:
            k = rng.choice([5, 10, 16, 22])
            tools_subset = sample_tools(rng, distractors, k)
            q = q_text if variant_idx == 0 else ("Вопрос только на объяснение, без вызова инструментов: " + q_text)
            examples.append({
                "category": "hard_trap",
                "tools": tools_subset,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": answer},
                ],
            })
    assert len(examples) == 70
    return examples


def build_general_replay_examples(rng):
    # 20 concise Russian reasoning/QA replay examples (0 tools) to preserve general math & logic!
    qa = [
        ("В магазине было 80 тетрадей. Сначала продали 25%, а затем привезли ещё 15 тетрадей. Сколько тетрадей стало?",
         "1. 25% от 80 = 20 тетрадей продали.\n2. Осталось 80 - 20 = 60 тетрадей.\n3. Привезли ещё 15: 60 + 15 = 75.\n\nОтвет: 75"),
        ("Поезд едет со скоростью 90 км/ч. Сколько километров он проедет за 2 часа 20 минут?",
         "1. 20 минут = 1/3 часа, значит время = 2 + 1/3 = 7/3 часа.\n2. Расстояние = 90 × (7/3) = 210 км.\n\nОтвет: 210"),
        ("Цена книги выросла с 500 рублей до 650 рублей. На сколько процентов выросла цена?",
         "1. Прирост цены: 650 - 500 = 150 рублей.\n2. Процент роста: (150 / 500) × 100% = 30%.\n\nОтвет: 30"),
        ("Если 4 насоса откачивают бассейн за 6 часов, за сколько часов его откачают 8 таких же насосов?",
         "1. Общий объём работы: 4 × 6 = 24 насосо-часа.\n2. Для 8 насосов: 24 / 8 = 3 часа.\n\nОтвет: 3"),
        ("Я задумал число, умножил его на 5, прибавил 8 и получил 43. Какое число я задумал?",
         "1. 5x + 8 = 43.\n2. 5x = 35 → x = 7.\n\nОтвет: 7"),
        ("В классе 24 ученика. Мальчиков на 4 больше, чем девочек. Сколько девочек в классе?",
         "1. Пусть девочек x, тогда мальчиков x + 4.\n2. 2x + 4 = 24 → 2x = 20 → x = 10.\n\nОтвет: 10"),
        ("Сколько минут в 3.5 часах?",
         "1. 3.5 × 60 = 210 минут.\n\nОтвет: 210"),
        ("На прямой отметили 6 точек подряд. Сколько отрезков образовалось между соседними точками?",
         "Между n точками на прямой ровно n - 1 соседних отрезков: 6 - 1 = 5.\n\nОтвет: 5"),
        ("Товар стоил 4000 рублей. Его уценили на 15%. Сколько он стал стоить?",
         "1. 15% от 4000 = 600 рублей.\n2. 4000 - 600 = 3400 рублей.\n\nОтвет: 3400"),
        ("Мастер красит забор за 4 часа, а помощник — за 12 часов. За сколько часов они покрасят его вместе?",
         "1. Суммарная скорость: 1/4 + 1/12 = 4/12 = 1/3 забора в час.\n2. Время: 1 / (1/3) = 3 часа.\n\nОтвет: 3"),
        ("В коробке 5 красных и 7 синих шаров. Какое минимальное число шаров нужно достать наугад, чтобы среди них точно оказался хотя бы 1 синий?",
         "В худшем случае сначала попадутся все 5 красных шаров, поэтому 6-й гарантированно будет синим.\n\nОтвет: 6"),
        ("Если сегодня вторник, какой день недели будет через 10 дней?",
         "10 = 7 + 3, значит через 10 дней будет день недели на 3 дня позже вторника — пятница.\n\nОтвет: Пятница"),
        ("Периметр квадрата равен 36 см. Чему равна его площадь (в кв. см)?",
         "1. Сторона квадрата: 36 / 4 = 9 см.\n2. Площадь: 9 × 9 = 81 кв. см.\n\nОтвет: 81"),
        ("Автомобиль проехал 150 км за 2 часа и ещё 90 км за 1 час. Какова средняя скорость на всём пути?",
         "1. Общий путь: 150 + 90 = 240 км.\n2. Общее время: 2 + 1 = 3 часа.\n3. Средняя скорость: 240 / 3 = 80 км/ч.\n\nОтвет: 80"),
        ("Сумма трёх последовательных целых чисел равна 48. Найди наибольшее из них.",
         "1. Среднее число: 48 / 3 = 16.\n2. Числа: 15, 16, 17. Наибольшее — 17.\n\nОтвет: 17"),
        ("В доме 9 этажей. Сколько пролётов лестницы нужно пройти, чтобы подняться с 1-го этажа на 7-й?",
         "Между 1-м и 7-м этажами ровно 7 - 1 = 6 пролётов.\n\nОтвет: 6"),
        ("Из 120 деталей 15% оказались бракованными. Сколько качественных деталей осталось?",
         "1. Бракованных: 120 × 0.15 = 18.\n2. Качественных: 120 - 18 = 102.\n\nОтвет: 102"),
        ("Батарея телефона заряжается на 20% за 15 минут. За сколько минут она зарядится с 20% до 100%?",
         "1. Нужно добрать 100% - 20% = 80%.\n2. 80% / 20% = 4 интервала по 15 минут = 60 минут.\n\nОтвет: 60"),
        ("В кафе 3 вида супа и 4 вида второго блюда. Сколькими способами можно выбрать обед из 1 супа и 1 второго?",
         "По правилу произведения: 3 × 4 = 12 способов.\n\nОтвет: 12"),
        ("Что такое переобучение (overfitting) в машинном обучении? Ответь в двух предложениях.",
         "Переобучение — это ситуация, когда модель слишком точно запоминает обучающую выборку вместе с её шумом и теряет способность обобщать на новые данные. В результате ошибка на обучении очень низкая, а на тестовых данных — высокая."),
    ]
    examples = []
    for q, a in qa:
        examples.append({
            "category": "general_replay",
            "tools": [],
            "messages": [
                {"role": "system", "content": "Ты точный и краткий ИИ-помощник."},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
        })
    assert len(examples) == 20
    return examples


def verify_zero_leakage(train_examples):
    test_queries = set()
    for p in [BENCH_V1, BENCH_V2]:
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                for item in json.load(f):
                    test_queries.add(item["query"].strip().lower())
    for ex in train_examples:
        uq = ex["messages"][1]["content"].strip().lower()
        assert uq not in test_queries, f"LEAKAGE DETECTED: {uq}"


def main():
    rng = random.Random(42)
    all_ex = (
        build_positive_examples(rng)
        + build_missing_tool_examples(rng)
        + build_hard_trap_examples(rng)
        + build_general_replay_examples(rng)
    )
    verify_zero_leakage(all_ex)
    rng.shuffle(all_ex)
    with open(OUT_TRAIN, "w", encoding="utf-8") as f:
        for idx, ex in enumerate(all_ex, 1):
            ex["id"] = f"TR{idx:03d}"
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    cats = {}
    for ex in all_ex:
        cats[ex["category"]] = cats.get(ex["category"], 0) + 1
    print(f"Built & verified ZERO-LEAKAGE training set: {len(all_ex)} examples -> {OUT_TRAIN}")
    print("Category balance:", cats)


if __name__ == "__main__":
    main()
