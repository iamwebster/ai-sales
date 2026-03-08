import logging
import os
from aiogram import Router, F
from aiogram.enums import ChatAction, ChatType
from aiogram.filters import CommandStart, Command
from aiogram.types import Message
from bot import dialog, transcribe

logger = logging.getLogger(__name__)
router = Router()

_processing: set[int] = set()


WELCOME_MESSAGE = (
    "Привет! 👋\n\n"
    "Мы помогаем ресторанам и тёмным кухням запустить собственный сайт и мобильное приложение для приёма заказов на доставку — без комиссий агрегаторов и под вашим брендом.\n\n"
    "В платформу уже встроено всё необходимое:\n"
    "• интеграция с товароучётными системами\n"
    "• приём и управление заказами\n"
    "• программа лояльности и промокоды\n"
    "• push-уведомления для гостей\n\n"
    "Я помогу подобрать подходящий тариф под ваш бизнес. Это займёт пару минут.\n\n"
    "Для начала — расскажите немного о вашем заведении. Это один ресторан или сеть?"
)


@router.message(CommandStart(), F.chat.type == ChatType.PRIVATE)
async def start(message: Message) -> None:
    dialog.reset(message.from_user.id)
    dialog.inject_assistant_message(message.from_user.id, WELCOME_MESSAGE)
    await message.answer(WELCOME_MESSAGE)


@router.message(Command("reset"), F.chat.type == ChatType.PRIVATE)
async def reset(message: Message) -> None:
    dialog.reset(message.from_user.id)
    await message.answer("Диалог сброшен. Начнём сначала — расскажите о ваших задачах.")


async def _notify_admin(message: Message, confirmed_tariff: str | None = None) -> None:
    user = message.from_user
    name = user.full_name
    username = f"@{user.username}" if user.username else "без username"

    try:
        summary = await dialog.summarize(user.id)
    except Exception as e:
        logger.error("Ошибка при генерации саммари: %s", e)
        summary = "Не удалось сгенерировать саммари."

    if confirmed_tariff:
        header = f"<b>Новая заявка на тариф!</b>\n\n<b>Тариф:</b> {confirmed_tariff}\n"
    else:
        header = "<b>Клиент хочет связаться с менеджером</b>\n\n"

    admin_text = (
        f"{header}"
        f"<b>Имя:</b> {name}\n"
        f"<b>Username:</b> {username}\n"
        f"<b>ID:</b> {user.id}\n\n"
        f"<b>О клиенте:</b>\n{summary}"
    )

    try:
        await message.bot.send_message(os.environ["GROUP_ID"], admin_text)
    except Exception as e:
        logger.error("Ошибка отправки уведомления админу: %s", e)


@router.message(F.voice, F.chat.type == ChatType.PRIVATE)
async def handle_voice(message: Message) -> None:
    user_id = message.from_user.id
    if user_id in _processing:
        return
    _processing.add(user_id)
    try:
        await message.bot.send_chat_action(message.chat.id, ChatAction.TYPING)

        try:
            file = await message.bot.get_file(message.voice.file_id)
            buffer = await message.bot.download_file(file.file_path)
            text = await transcribe.transcribe(buffer.read())
        except Exception as e:
            logger.error("Ошибка транскрибации: %s", e)
            await message.answer("Не удалось распознать голосовое сообщение. Попробуйте написать текстом.")
            return

        logger.info("Transcribed voice from %s: %s", user_id, text)

        try:
            reply, confirmed_tariff, transfer = await dialog.chat(user_id, text)
        except Exception as e:
            logger.error("Ошибка при обращении к LLM: %s", e)
            await message.answer("Произошла ошибка. Попробуйте повторить сообщение чуть позже.")
            return

        await message.answer(reply)

        if confirmed_tariff or transfer:
            await _notify_admin(message, confirmed_tariff)
    finally:
        _processing.discard(user_id)


@router.message(F.chat.type == ChatType.PRIVATE)
async def handle_message(message: Message) -> None:
    user_id = message.from_user.id
    if user_id in _processing:
        return
    _processing.add(user_id)
    try:
        logger.info("Message from %s: %s", user_id, message.text)
        await message.bot.send_chat_action(message.chat.id, ChatAction.TYPING)

        try:
            reply, confirmed_tariff, transfer = await dialog.chat(user_id, message.text or "")
        except Exception as e:
            logger.error("Ошибка при обращении к LLM: %s", e)
            await message.answer("Произошла ошибка. Попробуйте повторить сообщение чуть позже.")
            return

        await message.answer(reply)

        if confirmed_tariff or transfer:
            await _notify_admin(message, confirmed_tariff)
    finally:
        _processing.discard(user_id)
