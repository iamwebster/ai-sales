import logging
import os
from aiogram import Router
from aiogram.enums import ChatAction
from aiogram.filters import CommandStart, Command
from aiogram.types import Message
from bot import dialog

logger = logging.getLogger(__name__)
router = Router()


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


@router.message(CommandStart())
async def start(message: Message) -> None:
    dialog.reset(message.from_user.id)
    dialog.inject_assistant_message(message.from_user.id, WELCOME_MESSAGE)
    await message.answer(WELCOME_MESSAGE)


@router.message(Command("reset"))
async def reset(message: Message) -> None:
    dialog.reset(message.from_user.id)
    await message.answer("Диалог сброшен. Начнём сначала — расскажите о ваших задачах.")


@router.message()
async def handle_message(message: Message) -> None:
    logger.info("Message from %s: %s", message.from_user.id, message.text)
    await message.bot.send_chat_action(message.chat.id, ChatAction.TYPING)

    try:
        reply, confirmed_tariff = await dialog.chat(message.from_user.id, message.text or "")
    except Exception as e:
        logger.error("Ошибка при обращении к LLM: %s", e)
        await message.answer("Произошла ошибка. Попробуйте повторить сообщение чуть позже.")
        return

    if confirmed_tariff:
        user = message.from_user
        name = user.full_name
        username = f"@{user.username}" if user.username else "без username"

        try:
            summary = await dialog.summarize(user.id)
        except Exception as e:
            logger.error("Ошибка при генерации саммари: %s", e)
            summary = "Не удалось сгенерировать саммари."

        admin_text = (
            f"<b>Новая заявка на тариф!</b>\n\n"
            f"<b>Тариф:</b> {confirmed_tariff}\n"
            f"<b>Имя:</b> {name}\n"
            f"<b>Username:</b> {username}\n"
            f"<b>ID:</b> {user.id}\n\n"
            f"<b>О клиенте:</b>\n{summary}"
        )

        try:
            await message.bot.send_message(os.environ["ADMIN_ID"], admin_text)
        except Exception as e:
            logger.error("Ошибка отправки уведомления админу: %s", e)

        await message.answer(
            "Отлично! Наш менеджер свяжется с вами в ближайшее время. Спасибо за обращение!"
        )
        return

    await message.answer(reply)
