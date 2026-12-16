import asyncio
import logging
import os
import re

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.fsm.storage.memory import SimpleEventIsolation
from dotenv import load_dotenv

from bot.handlers import router

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


async def main() -> None:
    load_dotenv()

    required = ["BOT_TOKEN", "OPENROUTER_API_KEY", "GROQ_API_KEY", "GOOGLE_SHEETS_ID", "GROUP_ID"]
    missing = [k for k in required if not os.environ.get(k)]
    if missing:
        raise RuntimeError(f"Отсутствуют обязательные переменные окружения: {', '.join(missing)}")

    group_id = os.environ["GROUP_ID"]
    if not re.fullmatch(r"-[0-9]+", group_id) or int(group_id) >= 0:
        raise RuntimeError(f"GROUP_ID должен быть отрицательным числом, получено: {group_id!r}")

    bot = Bot(token=os.environ["BOT_TOKEN"], default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher(events_isolation=SimpleEventIsolation())
    dp.include_router(router)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
