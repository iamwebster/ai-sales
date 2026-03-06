# AI Sales Bot

Telegram-бот, который работает как ИИ-менеджер по продажам. Ведёт диалог с пользователем, выясняет потребности и подбирает подходящий тариф. Тарифы хранятся в Google Sheets и подтягиваются через API.

## Как это работает

1. Пользователь пишет боту в Telegram
2. Бот ведёт естественный диалог — задаёт уточняющие вопросы (размер команды, задачи, бюджет)
3. Когда информации достаточно — рекомендует тариф и отрабатывает возражения
4. Тарифы читаются из Google Sheets, кэшируются на 5 минут

## Стек

- Python 3.14
- [aiogram 3](https://docs.aiogram.dev/) — Telegram bot framework
- [OpenRouter](https://openrouter.ai/) (openai SDK) — LLM, модель `openai/gpt-4o-mini`
- [gspread](https://gspread.readthedocs.io/) + google-auth — чтение Google Sheets
- python-dotenv — переменные окружения
- uv — управление зависимостями

## Структура проекта

```
main.py               # Точка входа, запуск бота
bot/
  handlers.py         # Telegram-хендлеры (/start, /reset, обычные сообщения)
  dialog.py           # Логика диалога: system prompt, история, вызов LLM
  sheets.py           # Чтение тарифов из Google Sheets с кэшем
google_credentials.json  # Service account ключ (в .gitignore, не в репо)
.env                  # Секреты (в .gitignore, не в репо)
```

## Переменные окружения

Создать `.env` по образцу `.env.example`:

```
BOT_TOKEN=            # Telegram bot token (BotFather)
OPENROUTER_API_KEY=   # API ключ OpenRouter
GOOGLE_SHEETS_ID=     # ID Google таблицы из URL
```

## Google Sheets

Таблица должна быть доступна сервис-аккаунту. Первый лист (`sheet1`) читается целиком — каждая строка это один тариф. Заголовки колонок становятся ключами, значения — описанием.

Для подключения нужен файл `google_credentials.json` — ключ сервис-аккаунта Google Cloud с доступом к Sheets и Drive API.

## Запуск

```bash
uv sync
python main.py
```

## Команды бота

- `/start` — начать диалог (сбрасывает историю)
- `/reset` — сбросить диалог и начать заново

## Архитектурные детали

- История диалога хранится в памяти (`dict[user_id -> messages]`), при рестарте бота сбрасывается
- System prompt строится динамически: в него подставляются тарифы из Sheets
- LLM вызывается синхронно (openai SDK) внутри async-хендлера — при высокой нагрузке может блокировать event loop
