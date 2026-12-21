import argparse
import asyncio
import logging
import os
import re

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.fsm.storage.memory import SimpleEventIsolation
from dotenv import load_dotenv

from bot import chatgpt, dialog
from bot.handlers import router
from bot.profile import get_profile

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


async def main() -> None:
    load_dotenv()

    provider = dialog.model_provider()
    required = ["BOT_TOKEN", "GROQ_API_KEY", "GOOGLE_SHEETS_ID", "GROUP_ID"]
    if provider == "openrouter":
        required.append("OPENROUTER_API_KEY")
    missing = [k for k in required if not os.environ.get(k)]
    if missing:
        raise RuntimeError(f"Отсутствуют обязательные переменные окружения: {', '.join(missing)}")

    group_id = os.environ["GROUP_ID"]
    if not re.fullmatch(r"-[0-9]+", group_id) or int(group_id) >= 0:
        raise RuntimeError(f"GROUP_ID должен быть отрицательным числом, получено: {group_id!r}")

    get_profile()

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
    args = parser.parse_args()
    try:
        if args.chatgpt_login:
            asyncio.run(chatgpt.local_session.sign_in())
            print("Вход в ChatGPT выполнен.")
        elif args.chatgpt_models:
            models = asyncio.run(chatgpt.local_session.list_models())
            print("\n".join(models) if models else "У этой сессии ChatGPT нет доступных моделей.")
        else:
            asyncio.run(main())
    except chatgpt.SessionError as error:
        parser.exit(1, f"{error}\n")
