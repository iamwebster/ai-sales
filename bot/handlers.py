import asyncio
import logging
import os
from html import escape

from aiogram import Router, F
from aiogram.enums import ChatAction, ChatType
from aiogram.exceptions import TelegramAPIError, TelegramNetworkError, TelegramRetryAfter, TelegramServerError
from aiogram.filters import CommandStart, Command
from aiogram.types import Message
from bot import dialog, transcribe

logger = logging.getLogger(__name__)
router = Router()

WELCOME_MESSAGE = (
    "Привет! 👋\n\n"
    "Мы помогаем ресторанам запустить собственный сайт и мобильное приложение для приёма заказов на доставку — без комиссий агрегаторов и под вашим брендом.\n\n"
    "В платформу уже встроено всё необходимое:\n"
    "• интеграция с товароучётными системами\n"
    "• приём и управление заказами\n"
    "• программа лояльности и промокоды\n"
    "• push-уведомления для гостей\n\n"
    "Я помогу подобрать подходящий тариф под ваш бизнес. Это займёт пару минут.\n\n"
    "Для начала — расскажите немного о вашем заведении. Это один ресторан или сеть?"
)

DELIVERY_FAILED = "Не удалось передать запрос менеджеру. Пожалуйста, попробуйте ещё раз чуть позже."
REQUEST_FAILED = "Произошла ошибка. Попробуйте повторить сообщение чуть позже."


@router.message(CommandStart(), F.chat.type == ChatType.PRIVATE)
async def start(message: Message) -> None:
    dialog.reset(message.from_user.id)
    dialog.inject_assistant_message(message.from_user.id, WELCOME_MESSAGE)
    await message.answer(WELCOME_MESSAGE)


@router.message(Command("reset"), F.chat.type == ChatType.PRIVATE)
async def reset(message: Message) -> None:
    dialog.reset(message.from_user.id)
    await message.answer("Диалог сброшен. Начнём сначала — расскажите о ваших задачах.")


async def _notify_admin(message: Message, text: str, confirmed_tariff: str | None) -> bool:
    user = message.from_user
    name = escape(user.full_name)
    username = f"@{escape(user.username)}" if user.username else "без username"

    try:
        summary = await dialog.summarize(user.id, text)
    except Exception as error:
        logger.error("Ошибка при генерации саммари: %s", type(error).__name__)
        summary = f"Последнее сообщение клиента:\n{escape(text)}"

    if confirmed_tariff:
        header = f"<b>Новая заявка на тариф!</b>\n\n<b>Тариф:</b> {escape(confirmed_tariff)}\n"
    else:
        header = "<b>Клиент хочет связаться с менеджером</b>\n\n"

    admin_text = (
        f"{header}"
        f"<b>Имя:</b> {name}\n"
        f"<b>Username:</b> {username}\n"
        f"<b>ID:</b> {user.id}\n\n"
        f"<b>О клиенте:</b>\n{summary}"
    )

    group_id = int(os.environ["GROUP_ID"])
    for attempt in range(3):
        try:
            await message.bot.send_message(group_id, admin_text)
            return True
        except TelegramRetryAfter as error:
            delay = error.retry_after
        except (TelegramNetworkError, TelegramServerError):
            delay = 2 ** attempt
        except TelegramAPIError as error:
            logger.error("Ошибка отправки заявки: %s", type(error).__name__)
            return False

        if attempt == 2 or delay > 10:
            break
        await asyncio.sleep(delay)

    logger.error("Отправка заявки не удалась после временной ошибки Telegram")
    return False


async def _show_typing(message: Message) -> None:
    try:
        await message.bot.send_chat_action(message.chat.id, ChatAction.TYPING)
    except TelegramAPIError as error:
        logger.debug("Ошибка отправки статуса набора: %s", type(error).__name__)


async def _respond(message: Message, text: str) -> None:
    user_id = message.from_user.id
    try:
        reply, confirmed_tariff, transfer = await dialog.chat(user_id, text)
    except Exception as error:
        logger.error("Ошибка при подготовке ответа: %s", type(error).__name__)
        await message.answer(REQUEST_FAILED)
        return

    if confirmed_tariff or transfer:
        if not await _notify_admin(message, text, confirmed_tariff):
            reply = DELIVERY_FAILED
    await message.answer(reply)
    dialog.remember(user_id, text, reply)


@router.message(F.voice, F.chat.type == ChatType.PRIVATE)
async def handle_voice(message: Message) -> None:
    await _show_typing(message)
    try:
        file = await message.bot.get_file(message.voice.file_id)
        buffer = await message.bot.download_file(file.file_path)
        text = (await transcribe.transcribe(buffer.read())).strip()
        if not text:
            raise ValueError("Пустая транскрипция")
    except Exception as error:
        logger.error("Ошибка транскрибации: %s", type(error).__name__)
        await message.answer("Не удалось распознать голосовое сообщение. Попробуйте написать текстом.")
        return

    await _respond(message, text)


@router.message(F.text, F.chat.type == ChatType.PRIVATE)
async def handle_message(message: Message) -> None:
    await _show_typing(message)
    await _respond(message, message.text)


@router.message(F.chat.type == ChatType.PRIVATE)
async def handle_unsupported(message: Message) -> None:
    await message.answer("Напишите ваш вопрос текстом или отправьте голосовое сообщение.")
