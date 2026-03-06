import asyncio
import logging
import os

from aiogram import Bot, Dispatcher
from aiogram.types import Message
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

dp = Dispatcher()


@dp.message()
async def echo(message: Message) -> None:
    logger.info("Message from %s: %s", message.from_user.id, message.text)
    await message.reply(message.text or "")


async def main() -> None:
    load_dotenv()
    token = os.environ["BOT_TOKEN"]
    bot = Bot(token=token)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
