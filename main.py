import asyncio
import logging
import os

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from dotenv import load_dotenv

from bot.handlers import router

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


async def main() -> None:
    load_dotenv()

    required = ["BOT_TOKEN", "OPENROUTER_API_KEY", "GROQ_API_KEY", "GOOGLE_SHEETS_ID", "ADMIN_ID"]
    missing = [k for k in required if not os.environ.get(k)]
    if missing:
        raise RuntimeError(f"Отсутствуют обязательные переменные окружения: {', '.join(missing)}")

    admin_id = os.environ["ADMIN_ID"]
    if not admin_id.lstrip("-").isdigit():
        raise RuntimeError(f"ADMIN_ID должен быть числом, получено: {admin_id!r}")

    bot = Bot(token=os.environ["BOT_TOKEN"], default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher()
    dp.include_router(router)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
