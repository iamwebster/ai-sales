import logging
import os
from aiogram import Router
from aiogram.enums import ChatAction
from aiogram.filters import CommandStart, Command
from aiogram.types import Message
from bot import dialog

logger = logging.getLogger(__name__)
router = Router()


@router.message(CommandStart())
async def start(message: Message) -> None:
    dialog.reset(message.from_user.id)
    await message.answer(
        "Привет! Я помогу подобрать подходящий тариф для вашего бизнеса.\n"
        "Расскажите немного о себе — чем занимаетесь и какие задачи хотите решить?"
    )


@router.message(Command("reset"))
async def reset(message: Message) -> None:
    dialog.reset(message.from_user.id)
    await message.answer("Диалог сброшен. Начнём сначала — расскажите о ваших задачах.")


@router.message()
async def handle_message(message: Message) -> None:
    logger.info("Message from %s: %s", message.from_user.id, message.text)
    await message.bot.send_chat_action(message.chat.id, ChatAction.TYPING)
    reply, confirmed_tariff = dialog.chat(message.from_user.id, message.text or "")

    if confirmed_tariff:
        user = message.from_user
        name = user.full_name
        username = f"@{user.username}" if user.username else "без username"
        admin_text = (
            f"Новая заявка на тариф!\n\n"
            f"Тариф: {confirmed_tariff}\n"
            f"Имя: {name}\n"
            f"Username: {username}\n"
            f"ID: {user.id}"
        )
        await message.bot.send_message(os.environ["ADMIN_ID"], admin_text)

    await message.answer(reply)
