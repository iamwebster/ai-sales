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
from aiogram.types import (
    CallbackQuery, InaccessibleMessage, InlineKeyboardButton, InlineKeyboardMarkup, KeyboardButton, Message,
    ReplyKeyboardMarkup, ReplyKeyboardRemove,
)
from openai import APIError
from bot import chatgpt, dialog, sheets, transcribe
from bot.profile import get_profile
from bot.storage import Conversation, Delivery, PendingDelivery, Store

logger = logging.getLogger(__name__)
router = Router()

REQUEST_FAILED = "Произошла ошибка. Попробуйте повторить сообщение чуть позже."
ASK_PHONE = (
    "Нажмите «Поделиться номером» или напишите номер в чат.\n\n"
    "Какой телефон указать для связи с менеджером?"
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
CLARIFY_REFERENCE = "Эту отправку нельзя повторить из текущего диалога."
OFFER_HANDOFF = "Передать заявку менеджеру?"
CONFIRM_HANDOFF = re.compile(r"(?:да|давайте|конечно|согласна?|подтверждаю|передавайте|передайте)[.!]?", re.IGNORECASE)
RETRY = re.compile(r"повтори отправку №\s*([0-9]{1,18})[.!]?", re.IGNORECASE)
NEW_REQUEST = "new_request:"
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


def _new_request_button(submitted_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text="Новая заявка", callback_data=f"{NEW_REQUEST}{submitted_id}"),
    ]])


async def _reply_if_submitted(message: Message, state: Conversation) -> bool:
    if state.submitted_id is None:
        return False
    next_request = "Для другого мероприятия" if get_profile().sound_rental else "Для нового заказа"
    await message.answer(
        f"Заявка №{state.submitted_id} уже передана менеджеру. {next_request} нажмите «Новая заявка».",
        reply_markup=_new_request_button(state.submitted_id),
    )
    return True


async def _start_request(message: Message) -> None:
    welcome = get_profile().welcome
    state = Conversation(history=[{"role": "assistant", "content": welcome}])
    await asyncio.to_thread(Store().save, message.chat.id, state)
    await message.answer(welcome, parse_mode=None, reply_markup=ReplyKeyboardRemove())


@router.message(CommandStart(), F.chat.type == ChatType.PRIVATE)
async def start(message: Message) -> None:
    state = await asyncio.to_thread(Store().load, message.from_user.id)
    if not await _reply_if_submitted(message, state):
        await _start_request(message)


@router.callback_query(F.data.startswith(NEW_REQUEST), F.message.chat.type == ChatType.PRIVATE)
async def new_request(callback: CallbackQuery) -> None:
    state = await asyncio.to_thread(Store().load, callback.from_user.id)
    message = callback.message
    if (
        message is None or isinstance(message, InaccessibleMessage)
        or state.submitted_id is None or callback.data != f"{NEW_REQUEST}{state.submitted_id}"
    ):
        await callback.answer("Эта кнопка уже неактуальна.")
        return
    await callback.answer()
    await _start_request(message)


@router.message(Command("reset"), F.chat.type == ChatType.PRIVATE)
async def reset(message: Message) -> None:
    store = Store()
    user_id = message.from_user.id
    state = await asyncio.to_thread(store.load, user_id)
    if await _reply_if_submitted(message, state):
        return
    state.clear_draft()
    await asyncio.to_thread(store.save, user_id, state)
    await message.answer(
        "Диалог и черновик сброшены. Чем могу помочь?", reply_markup=ReplyKeyboardRemove(),
    )


@router.message(F.chat.type.in_({ChatType.GROUP, ChatType.SUPERGROUP}), Command("refresh_prices"))
async def refresh_prices(message: Message) -> None:
    if message.chat.id != int(os.environ["GROUP_ID"]):
        return

    source = "CSV" if sheets.price_file() else "Google Sheets"
    try:
        await sheets.get_tariffs(force_refresh=True)
    except Exception:
        await message.reply(f"Не удалось обновить прайс из {source}. Попробуйте ещё раз позже.")
    else:
        await message.reply(f"Прайс обновлён из {source}.")


async def _notify_admin(message: Message, delivery: Delivery) -> str:
    user = message.from_user
    username = f"@{escape(user.username)}" if user.username else "без username"
    fields = delivery.details.copy()
    tariff_display_name = fields.pop("tariff_display_name", "")
    tariff = fields.get("tariff")
    if tariff and tariff_display_name and tariff_display_name != tariff:
        fields["tariff"] = f"{tariff_display_name} ({tariff})"
    labels = dialog.DETAIL_LABELS | get_profile().labels
    details = "\n".join(
        f"<b>{escape(labels[key])}:</b> {escape(value)}"
        for key, value in fields.items() if value and key != "quote"
    )
    if quote := fields.get("quote"):
        quote_section = f"<b>{dialog.DETAIL_LABELS['quote']}</b>\n{escape(quote)}"
        details = f"{details}\n\n{quote_section}" if details else quote_section
    admin_text = (
        f"<b>Новая заявка {delivery.reference}</b>\n\n"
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
    return f"Заявка {delivery.reference} передана менеджеру."


async def _send(
    message: Message, store: Store, state: Conversation, details: dict[str, str],
    *, draft_id: str | None = None, retry: Delivery | None = None,
) -> str | None:
    phone = _normalize_phone(details.get("phone", ""))
    if phone is None:
        state.pending_delivery = PendingDelivery(details.copy(), draft_id=draft_id, retry_id=retry.id if retry else None)
        return ASK_PHONE

    user_id = message.from_user.id
    state.pending_delivery = None
    if state.services:
        details = {**details, "services": ", ".join(f"{k} - {v}" for k, v in state.services.items())}
    delivery = await asyncio.to_thread(
        store.prepare, user_id, message.message_id, state, {**details, "phone": phone},
        draft_id=draft_id, retry=retry,
    )
    if delivery is None:
        return None

    status = await _notify_admin(message, delivery)
    if status == "sent":
        state.clear_draft()
        state.submitted_id = delivery.id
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


def _priced_order(state: Conversation) -> tuple[dict[str, str], dict[str, str]]:
    keys = {"tariff", "equipment", "venue"}
    if not get_profile().sound_rental:
        keys.update({"event", "guests", "date"})
    return (
        {key: state.details[key] for key in keys if key in state.details},
        {service: choice for service, choice in state.services.items() if choice != "нет"},
    )


async def _reply(
    message: Message, text: str, store: Store, state: Conversation, attempt: Delivery | None, phone: str | None,
) -> str | None:
    profile = get_profile()
    if (
        profile.sound_rental and not state.draft_id
        and profile.welcome.endswith("Сколько гостей вы ожидаете?")
        and state.history == [{"role": "assistant", "content": profile.welcome}]
    ):
        if guests := GUEST_COUNT.fullmatch(text.strip()):
            state.start_draft()
            state.details["guests"] = guests[1]
            return (
                f"Поняла, гостей будет {guests[1]}.\n\nКакой формат мероприятия планируете "
                "- презентацию, юбилей, свадьбу или что-то другое?"
            )

    retry_command = RETRY.fullmatch(text.strip())
    if retry_command:
        if attempt is None or attempt.id != int(retry_command[1]):
            return CLARIFY_REFERENCE
        if attempt.status != "failed":
            return _delivery_reply(attempt, attempt.status)
        details = {**state.details, "phone": phone} if phone else state.details
        return await _send(message, store, state, details, draft_id=state.draft_id, retry=attempt)
    if state.handoff_offered and CONFIRM_HANDOFF.fullmatch(text.strip()):
        decision = dialog.Decision(action="submit", scope="current", reply="")
        tariff = None
    else:
        decision, tariff = await dialog.chat(state, text)
    state.handoff_offered = False

    tariff_details = {}
    if tariff:
        tariff_details["tariff"] = tariff
        if display_name := (decision.tariff_display_name or "").strip():
            tariff_details["tariff_display_name"] = display_name
    unknown_tariff = decision.tariff and tariff is None

    if decision.scope == "new":
        state.start_draft()
        attempt = None
    elif state.draft_id is None and (
        (phone and decision.action == "consult")
        or decision.scope == "current" and decision.action == "consult"
        or decision.action == "submit" or decision.offer_handoff
    ):
        state.start_draft(preserve_history=True)

    order_before = _priced_order(state)
    active = state.draft_id and (decision.scope != "none" or decision.action == "submit")
    if active:
        for item in decision.service_answers:
            state.services[item.service] = item.choice
        for key, value in decision.details.model_dump(exclude_none=True).items():
            if key == "contact" and _phone_from_text(value):
                continue
            if value.strip():
                state.details[key] = value.strip()
            else:
                state.details.pop(key, None)
        if decision.tariff == "" or (tariff and tariff != state.details.get("tariff")):
            state.details.pop("tariff", None)
            state.details.pop("tariff_display_name", None)
        state.details.update(tariff_details)
    if state.draft_id and phone:
        state.details["phone"] = phone

    quote = dialog.format_quote(decision.quote) if decision.quote else ""
    if active:
        order_changed = order_before != _priced_order(state)
        if order_changed or decision.quote == []:
            state.details.pop("quote", None)
        if quote and (decision.action == "consult" or "quote" not in state.details):
            state.details["quote"] = quote

    if decision.action == "consult":
        reply = dialog.telegram_html(decision.reply.strip())
        if quote:
            reply = f"{reply}\n\n{escape(quote)}" if reply else escape(quote)
        if state.draft_id and decision.option_question is not None:
            option_question = decision.option_question.strip()
            if not option_question or "?" in option_question:
                state.option_question = option_question
                state.option_service = (decision.option_service or "") if option_question else ""
        if "?" in reply:
            return reply
        if decision.next_question and "?" in decision.next_question:
            question = dialog.telegram_html(decision.next_question.strip())
            guest_acknowledgement = profile.sound_rental and dialog.GUEST_COUNT_ACKNOWLEDGEMENT.fullmatch(reply)
            separator = " " if guest_acknowledgement else "\n\n"
            return separator.join(filter(None, (reply, question)))
        if state.option_question and (decision.option_question or decision.offer_handoff):
            question = dialog.telegram_html(state.option_question)
        elif state.draft_id and decision.offer_handoff:
            if not quote and (saved_quote := state.details.get("quote")):
                reply = "\n\n".join(filter(None, (reply, escape(saved_quote))))
            state.handoff_offered = True
            question = OFFER_HANDOFF
        elif state.pending_delivery:
            question = ASK_PHONE
        elif state.option_question:
            question = dialog.telegram_html(state.option_question)
        elif decision.scope != "none" and state.details.get("tariff"):
            state.handoff_offered = True
            question = OFFER_HANDOFF
        else:
            return reply
        return "\n\n".join(filter(None, (reply, question)))

    if unknown_tariff:
        return "Какой вариант вы хотите передать менеджеру?"
    if attempt and attempt.status != "failed":
        return _delivery_reply(attempt, attempt.status)
    return await _send(
        message, store, state, state.details, draft_id=state.draft_id, retry=attempt,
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
        if await _reply_if_submitted(message, state):
            return
        pending = state.pending_delivery
        contact = getattr(message, "contact", None)
        if contact is not None:
            phone = _normalize_phone("+" + contact.phone_number.lstrip("+")) if contact.user_id == user_id else None
        else:
            phone = _phone_from_text(text)
        attempt = await asyncio.to_thread(store.draft_delivery, user_id, state.draft_id)
        stage = "prepare_reply"
        if pending and phone:
            retry = attempt if attempt and attempt.id == pending.retry_id else None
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
                    draft_id=pending.draft_id, retry=retry,
                )
        elif contact is not None:
            if phone is None:
                reply = "Какой у вас номер телефона?"
            else:
                if state.draft_id is None:
                    state.start_draft()
                state.details["phone"] = phone
                reply = "Номер телефона сохранён. Чем могу помочь?"
        else:
            reply = await _reply(message, text, store, state, attempt, phone)
        if reply is None:
            return
        stage = "save_state"
        if state.submitted_id is not None:
            markup = _new_request_button(state.submitted_id)
        else:
            dialog.remember(state, "Клиент отправил контакт." if contact is not None else text, reply)
            await asyncio.to_thread(store.save, user_id, state)
        if state.pending_delivery:
            markup = CONTACT_KEYBOARD
        elif pending and markup is None:
            markup = ReplyKeyboardRemove()
    except dialog.CompletionError as error:
        logger.error("Ошибка ответа %s: message_id=%s reason=%s generation_id=%s",
                     dialog.model_provider_name(), message.message_id, error.reason, error.generation_id)
        reply = REQUEST_FAILED
    except APIError as error:
        logger.error("Ошибка запроса к %s: message_id=%s type=%s status=%s request_id=%s code=%s",
                     dialog.model_provider_name(), message.message_id, type(error).__name__,
                     getattr(error, "status_code", None), getattr(error, "request_id", None),
                     getattr(error, "code", None))
        reply = REQUEST_FAILED
    except chatgpt.SessionError as error:
        logger.error("Ошибка сессии ChatGPT: message_id=%s reason=%s", message.message_id, error)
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
    state = await asyncio.to_thread(Store().load, message.from_user.id)
    if await _reply_if_submitted(message, state):
        return
    if not os.getenv("GROQ_API_KEY", "").strip():
        await message.answer("Голосовые сообщения отключены. Напишите, пожалуйста, текстом.")
        return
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
    state = await asyncio.to_thread(Store().load, message.from_user.id)
    if not await _reply_if_submitted(message, state):
        if os.getenv("GROQ_API_KEY", "").strip():
            await message.answer("Можете написать ваш вопрос текстом или отправить голосовое сообщение?")
        else:
            await message.answer("Напишите, пожалуйста, ваш вопрос текстом.")
