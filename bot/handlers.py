import asyncio
import logging
import os
import re
import traceback
from contextlib import asynccontextmanager
from html import escape
from pathlib import Path

from aiogram import Router, F
from aiogram.enums import ChatAction, ChatType
from aiogram.exceptions import TelegramAPIError, TelegramNetworkError, TelegramRetryAfter, TelegramServerError
from aiogram.filters import CommandStart, Command
from aiogram.types import KeyboardButton, Message, ReplyKeyboardMarkup, ReplyKeyboardRemove
from openai import APIError
from bot import dialog, sheets, transcribe
from bot.storage import Conversation, Delivery, PendingDelivery, Store

logger = logging.getLogger(__name__)
router = Router()

WELCOME_MESSAGE = (
    "Здравствуйте. Помогу подобрать звуковое оборудование для вашего мероприятия и сориентирую по стоимости.\n\n"
    "Сколько гостей вы ожидаете?"
)

REQUEST_FAILED = "Произошла ошибка. Попробуйте повторить сообщение чуть позже."
ASK_PHONE = (
    "Чтобы передать запрос менеджеру, оставьте свой номер телефона. "
    "Нажмите «Поделиться номером» или напишите его в чат."
)
CONTACT_KEYBOARD = ReplyKeyboardMarkup(
    keyboard=[[KeyboardButton(text="Поделиться номером", request_contact=True)]],
    resize_keyboard=True,
    one_time_keyboard=True,
)
PHONE_NUMBER = re.compile(r"\+?[0-9(][0-9()\s-]*[0-9]")
PHONE_IN_TEXT = re.compile(
    r"(?:(?:\b(?:телефон|номер телефона|мой номер|позвоните(?: мне)?)\s*[:—-]?\s*)|(?=\+))"
    r"(?P<number>\+?[0-9(][0-9() \u00a0\u202f-]*[0-9])(?!\w)",
    re.IGNORECASE,
)
CLARIFY_REFERENCE = "Уточните номер заявки или дату мероприятия, о котором идёт речь."
REFERENCE = re.compile(r"(?:№|#|\bномер\s+)\s*([0-9]{1,18})(?![0-9])", re.IGNORECASE)
RETRY = re.compile(r"повтори отправку №\s*([0-9]{1,18})[.!]?", re.IGNORECASE)
GUEST_COUNT = re.compile(
    r"(?:(?:здравствуйте|привет|добрый (?:день|вечер)|доброе утро)[,.!]?\s+)?"
    r"([1-9][0-9]{0,5})(?:\s+(?:человека?|гост(?:ь|я|ей)|чел\.?))?[.!]?",
    re.IGNORECASE,
)


def _normalize_phone(value: str) -> str | None:
    value = value.strip()
    if not PHONE_NUMBER.fullmatch(value):
        return None
    digits = re.sub(r"[^0-9]", "", value)
    if value.startswith("+"):
        return f"+{digits}" if 8 <= len(digits) <= 15 and digits[0] != "0" else None
    return digits if len(digits) in (10, 11) else None


def _phone_from_text(text: str) -> str | None:
    if phone := _normalize_phone(text):
        return phone
    for match in PHONE_IN_TEXT.finditer(text):
        if phone := _normalize_phone(match["number"]):
            return phone
    return None


@router.message(CommandStart(), F.chat.type == ChatType.PRIVATE)
async def start(message: Message) -> None:
    state = Conversation(history=[{"role": "assistant", "content": WELCOME_MESSAGE}])
    await asyncio.to_thread(Store().save, message.from_user.id, state)
    await message.answer(WELCOME_MESSAGE, reply_markup=ReplyKeyboardRemove())


@router.message(Command("reset"), F.chat.type == ChatType.PRIVATE)
async def reset(message: Message) -> None:
    await asyncio.to_thread(Store().save, message.from_user.id, Conversation())
    await message.answer(
        "Диалог и черновик сброшены. Расскажите, чем вам помочь.", reply_markup=ReplyKeyboardRemove(),
    )


@router.message(F.chat.type.in_({ChatType.GROUP, ChatType.SUPERGROUP}), Command("refresh_prices"))
async def refresh_prices(message: Message) -> None:
    if message.chat.id != int(os.environ["GROUP_ID"]):
        return

    try:
        await sheets.get_tariffs(force_refresh=True)
    except Exception:
        await message.reply("Не удалось обновить прайс из Google Sheets. Попробуйте ещё раз позже.")
    else:
        await message.reply("Прайс обновлён из Google Sheets.")


async def _notify_admin(message: Message, delivery: Delivery) -> str:
    user = message.from_user
    username = f"@{escape(user.username)}" if user.username else "без username"
    header = (
        f"Уточнение к заявке №{delivery.lead_id} (сообщение {delivery.reference})"
        if delivery.lead_id else f"Новая заявка {delivery.reference}"
    )
    fields = delivery.details.copy()
    tariff_display_name = fields.pop("tariff_display_name", "")
    tariff = fields.get("tariff")
    if tariff and tariff_display_name and tariff_display_name != tariff:
        fields["tariff"] = f"{tariff_display_name} ({tariff})"
    details = "\n".join(
        f"<b>{dialog.DETAIL_LABELS[key]}:</b> {escape(value)}"
        for key, value in fields.items() if value
    )
    admin_text = (
        f"<b>{header}</b>\n\n"
        f"<b>Имя:</b> {escape(user.full_name)}\n"
        f"<b>Username:</b> {username}\n"
        f"<b>Telegram ID:</b> {user.id}\n\n"
        f"{details or 'Клиент попросил связаться с менеджером.'}"
    )

    group_id = int(os.environ["GROUP_ID"])
    for attempt in range(3):
        try:
            await message.bot.send_message(group_id, admin_text)
            return "sent"
        except TelegramRetryAfter as error:
            if attempt == 2 or error.retry_after > 10:
                return "failed"
            await asyncio.sleep(error.retry_after)
        except (TelegramNetworkError, TelegramServerError) as error:
            logger.warning("Неизвестен результат отправки %s: %s", delivery.reference, type(error).__name__)
            return "uncertain"
        except TelegramAPIError as error:
            logger.error("Ошибка отправки %s: %s", delivery.reference, type(error).__name__)
            return "failed"


def _delivery_reply(delivery: Delivery, status: str) -> str:
    if status in {"sending", "uncertain"}:
        return f"Не удалось подтвердить отправку {delivery.reference}. Уточните у менеджера по этому номеру."
    if status == "failed":
        return f"Запрос {delivery.reference} не дошёл до менеджера. Напишите «повтори отправку {delivery.reference}»."
    if delivery.lead_id:
        return f"Запрос на изменение по заявке №{delivery.lead_id} передан менеджеру. Номер уточнения {delivery.reference}."
    return f"Заявка {delivery.reference} передана менеджеру."


async def _send(
    message: Message, store: Store, state: Conversation, details: dict[str, str],
    *, lead_id: int | None = None, draft_id: str | None = None, retry: Delivery | None = None,
) -> str | None:
    phone = _normalize_phone(details.get("phone", ""))
    if phone is None:
        state.pending_delivery = PendingDelivery(details.copy(), lead_id, draft_id, retry.id if retry else None)
        return ASK_PHONE

    user_id = message.from_user.id
    state.pending_delivery = None
    delivery = await asyncio.to_thread(
        store.prepare, user_id, message.message_id, state, {**details, "phone": phone},
        lead_id=lead_id, draft_id=draft_id, retry=retry,
    )
    if delivery is None:
        return None

    status = await _notify_admin(message, delivery)
    if status == "sent" and delivery.draft_id and delivery.draft_id == state.draft_id:
        state.clear_draft()
    await asyncio.to_thread(store.finish, user_id, delivery, status, state)
    return _delivery_reply(delivery, status)


async def _show_typing(message: Message) -> None:
    try:
        await message.bot.send_chat_action(message.chat.id, ChatAction.TYPING)
    except TelegramAPIError as error:
        logger.debug("Ошибка отправки статуса набора: %s", type(error).__name__)


@asynccontextmanager
async def _while_typing(message: Message):
    typing = asyncio.create_task(_show_typing(message))
    try:
        yield
    finally:
        typing.cancel()
        await asyncio.gather(typing, return_exceptions=True)


async def _reply(
    message: Message, text: str, store: Store, state: Conversation, deliveries: list[Delivery],
    reference: int | None, phone: str | None,
) -> str | None:
    if not state.draft_id and state.history == [
        {"role": "assistant", "content": WELCOME_MESSAGE},
    ]:
        if guests := GUEST_COUNT.fullmatch(text.strip()):
            state.start_draft()
            state.details["guests"] = guests[1]
            return (
                f"Поняла, гостей будет {guests[1]}. Какой формат мероприятия планируете? "
                "Например, презентация, юбилей, свадьба или что-то другое."
            )

    retry_command = RETRY.fullmatch(text.strip())
    if retry_command:
        decision = dialog.Decision(action="retry", reference=int(retry_command[1]), reply="")
        tariff = None
    else:
        decision, tariff = await dialog.chat(state, text, deliveries)
    target_id = reference if reference is not None else decision.reference
    target = next((item for item in deliveries if item.id == target_id), None)

    if decision.action == "status":
        return _delivery_reply(target, target.status) if target else CLARIFY_REFERENCE

    if decision.action == "retry":
        if target is None:
            return CLARIFY_REFERENCE
        if target.status != "failed":
            return _delivery_reply(target, target.status)
        details = state.details if target.draft_id and target.draft_id == state.draft_id else target.details
        if phone:
            details = {**details, "phone": phone}
        return await _send(
            message, store, state, details, lead_id=target.lead_id, draft_id=target.draft_id, retry=target,
        )

    tariff_details = {}
    if tariff:
        tariff_details["tariff"] = tariff
        if display_name := (decision.tariff_display_name or "").strip():
            tariff_details["tariff_display_name"] = display_name
    unknown_tariff = decision.tariff and tariff is None

    if decision.action == "update":
        if target is None or target.status != "sent" or target.lead_id or not decision.change.strip():
            return CLARIFY_REFERENCE
        if unknown_tariff:
            return "Какой вариант вы хотите передать менеджеру?"
        details = {"change": decision.change.strip(), **tariff_details}
        last_update = next((item for item in deliveries if item.lead_id == target.id), None)
        if update_phone := phone or target.details.get("phone"):
            details["phone"] = update_phone
        if last_update and last_update.details == details:
            if last_update.status != "failed":
                return _delivery_reply(last_update, last_update.status)
            return await _send(
                message, store, state, details, lead_id=target.id, retry=last_update,
            )
        return await _send(message, store, state, details, lead_id=target.id)

    if decision.scope == "new":
        state.start_draft()
    elif state.draft_id is None and (
        (phone and decision.action == "consult")
        or (not deliveries and (decision.scope == "current" or decision.action == "submit"))
    ):
        state.start_draft()

    if state.draft_id and (decision.scope != "none" or decision.action == "submit"):
        for key, value in decision.details.model_dump(exclude_none=True).items():
            if key == "contact" and _phone_from_text(value):
                continue
            if value.strip():
                state.details[key] = value.strip()
            else:
                state.details.pop(key, None)
    if state.draft_id and phone:
        state.details["phone"] = phone

    if decision.action == "consult":
        return dialog.telegram_html(decision.reply)

    if unknown_tariff:
        return "Какой вариант вы хотите передать менеджеру?"
    if not state.draft_id or (deliveries and not state.details):
        return "Это заявка на новое мероприятие или вопрос по уже переданной? Если мероприятие новое, расскажите о нём."
    if tariff:
        state.details.pop("tariff_display_name", None)
        state.details.update(tariff_details)

    previous_attempt = next(
        (item for item in deliveries if item.draft_id == state.draft_id), None,
    )
    if previous_attempt and previous_attempt.status != "failed":
        return _delivery_reply(previous_attempt, previous_attempt.status)
    return await _send(
        message, store, state, state.details, draft_id=state.draft_id, retry=previous_attempt,
    )


async def _respond(message: Message, text: str) -> None:
    user_id = message.from_user.id
    store = Store()
    stage = "load_state"
    markup = None
    try:
        if await asyncio.to_thread(store.seen, user_id, message.message_id):
            return
        state = await asyncio.to_thread(store.load, user_id)
        pending = state.pending_delivery
        contact = getattr(message, "contact", None)
        if contact is not None:
            phone = _normalize_phone("+" + contact.phone_number.lstrip("+")) if contact.user_id == user_id else None
        else:
            phone = _phone_from_text(text)
        match = REFERENCE.search(text)
        reference = int(match[1]) if match else None
        lookup_id = pending.retry_id if pending and phone and pending.retry_id else reference
        deliveries = await asyncio.to_thread(store.recent, user_id, lookup_id, state.draft_id)
        stage = "prepare_reply"
        if pending and phone:
            retry = next((item for item in deliveries if item.id == pending.retry_id), None)
            if pending.retry_id and (retry is None or retry.status != "failed"):
                state.pending_delivery = None
                reply = _delivery_reply(retry, retry.status) if retry else CLARIFY_REFERENCE
            else:
                details = {**pending.details, "phone": phone}
                if pending.draft_id and pending.draft_id == state.draft_id:
                    state.details["phone"] = phone
                    details = state.details
                reply = await _send(
                    message, store, state, details,
                    lead_id=pending.lead_id, draft_id=pending.draft_id, retry=retry,
                )
        elif contact is not None:
            if phone is None:
                reply = "Поделитесь своим номером через кнопку или напишите его в чат."
            else:
                if state.draft_id is None:
                    state.start_draft()
                state.details["phone"] = phone
                reply = "Номер телефона сохранила. Чем могу помочь?"
        else:
            reply = await _reply(message, text, store, state, deliveries, reference, phone)
        if reply is None:
            return
        stage = "save_state"
        dialog.remember(state, "Клиент отправил контакт." if contact is not None else text, reply)
        await asyncio.to_thread(store.save, user_id, state)
        if state.pending_delivery:
            markup = CONTACT_KEYBOARD
        elif pending:
            markup = ReplyKeyboardRemove()
    except dialog.CompletionError as error:
        logger.error("Ошибка ответа OpenRouter: message_id=%s reason=%s generation_id=%s",
                     message.message_id, error.reason, error.generation_id)
        reply = REQUEST_FAILED
    except APIError as error:
        logger.error("Ошибка запроса к OpenRouter: message_id=%s type=%s status=%s request_id=%s",
                     message.message_id, type(error).__name__,
                     getattr(error, "status_code", None), getattr(error, "request_id", None))
        reply = REQUEST_FAILED
    except Exception as error:
        origin = traceback.extract_tb(error.__traceback__)[-1]
        logger.error("Ошибка обработки: message_id=%s stage=%s type=%s source=%s:%s",
                     message.message_id, stage, type(error).__name__,
                     Path(origin.filename).name, origin.lineno)
        reply = REQUEST_FAILED
    if markup is None:
        await message.answer(reply)
    else:
        await message.answer(reply, reply_markup=markup)


@router.message(F.voice, F.chat.type == ChatType.PRIVATE)
async def handle_voice(message: Message) -> None:
    async with _while_typing(message):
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
    async with _while_typing(message):
        await _respond(message, message.text)


@router.message(F.contact, F.chat.type == ChatType.PRIVATE)
async def handle_contact(message: Message) -> None:
    await _respond(message, "")


@router.message(F.chat.type == ChatType.PRIVATE)
async def handle_unsupported(message: Message) -> None:
    await message.answer("Напишите ваш вопрос текстом или отправьте голосовое сообщение.")
