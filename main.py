import argparse
import asyncio
import logging
import os
import re
import sqlite3

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatType, ParseMode
from aiogram.exceptions import TelegramAPIError
from aiogram.fsm.storage.memory import SimpleEventIsolation
from aiogram.utils.token import TokenValidationError, validate_token
from dotenv import load_dotenv

from bot import chatgpt, dialog, sheets
from bot.handlers import router
from bot.profile import ROOT, get_profile
from bot.storage import Store

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def validate_bot_token() -> None:
    try:
        validate_token(os.getenv("BOT_TOKEN", ""))
    except TokenValidationError:
        raise RuntimeError("Проверьте формат BOT_TOKEN от BotFather.") from None


async def show_groups() -> None:
    load_dotenv(ROOT / ".env")
    validate_bot_token()
    try:
        async with Bot(token=os.environ["BOT_TOKEN"]) as bot:
            updates = await bot.get_updates(timeout=5, allowed_updates=["message"])
    except TelegramAPIError as error:
        raise RuntimeError(
            f"Telegram ({type(error).__name__}): проверьте токен, сеть и отсутствие другого polling или webhook."
        ) from None
    groups = {
        update.message.chat.id: update.message.chat.title for update in updates
        if update.message and update.message.chat.type in (ChatType.GROUP, ChatType.SUPERGROUP)
        and (update.message.text or "").split("@")[0] == "/group_id"
    }
    if not groups:
        raise RuntimeError("Отправьте /group_id@ИмяБота в группу и повторите команду.")
    for group_id, title in groups.items():
        print(f"{title}  GROUP_ID={group_id}")


async def main(*, check: bool = False) -> None:
    load_dotenv(ROOT / ".env")

    provider = dialog.model_provider()
    required = ["BOT_TOKEN", "GROUP_ID"]
    if provider == "openrouter":
        required.append("OPENROUTER_API_KEY")
    missing = [k for k in required if not os.getenv(k, "").strip()]
    if missing:
        raise RuntimeError(f"Отсутствуют обязательные переменные окружения: {', '.join(missing)}")

    group_id = os.environ["GROUP_ID"]
    if not re.fullmatch(r"-[0-9]+", group_id) or int(group_id) >= 0:
        raise RuntimeError(f"GROUP_ID должен быть отрицательным числом, получено: {group_id!r}")

    validate_bot_token()
    profile = get_profile()
    store = Store()
    if not store.path.strip() or store.path == ":memory:":
        raise RuntimeError("BOT_DB_PATH должен указывать на файл SQLite.")
    try:
        with store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
    except sqlite3.Error as error:
        raise RuntimeError(f"Проверьте BOT_DB_PATH и права записи: {error}") from None
    try:
        catalog = await sheets.get_tariffs()
    except sheets.CatalogError:
        raise
    except Exception as error:
        raise RuntimeError(
            f"Google Sheets ({type(error).__name__}): проверьте google_credentials.json, "
            "GOOGLE_SHEETS_ID, доступ к таблице и заголовки первого листа."
        ) from None
    logger.info("Профиль %s, позиций %d, допуслуг %d, провайдер %s, голос %s",
                profile.directory, len(catalog.names), len(catalog.services), provider,
                "включён" if os.getenv("GROQ_API_KEY", "").strip() else "отключён")
    if check:
        print("Конфигурация, база и прайс проверены. Telegram, модель и Groq не вызывались.")
        return

    if provider == "chatgpt_subscription":
        model = await chatgpt.local_session.prepare()
        logger.info("Используется подписка ChatGPT, модель %s", model)

    bot = Bot(token=os.environ["BOT_TOKEN"], default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher(events_isolation=SimpleEventIsolation())
    dp.include_router(router)
    await dp.start_polling(bot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--chatgpt-login", action="store_true", help="Повторно войти в ChatGPT")
    commands.add_argument("--chatgpt-models", action="store_true", help="Показать модели подписки ChatGPT")
    commands.add_argument("--check", action="store_true", help="Проверить настройки, SQLite и прайс без запуска бота")
    commands.add_argument("--group-id", action="store_true", help="Найти ID группы по команде /group_id")
    args = parser.parse_args()
    try:
        if args.group_id:
            asyncio.run(show_groups())
        elif args.chatgpt_login:
            asyncio.run(chatgpt.local_session.sign_in())
            print("Вход в ChatGPT выполнен.")
        elif args.chatgpt_models:
            models = asyncio.run(chatgpt.local_session.list_models())
            print("\n".join(models) if models else "У этой сессии ChatGPT нет доступных моделей.")
        else:
            asyncio.run(main(check=args.check))
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")
