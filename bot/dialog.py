import asyncio
import json
import logging
import os
import re
from decimal import Decimal
from html import escape, unescape
from time import perf_counter
from typing import Literal

from openai import APIError, AsyncOpenAI
from openai.types.chat import ChatCompletion
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from bot import chatgpt
from bot.profile import get_profile
from bot.storage import Conversation
from bot.sheets import TariffCatalog, get_tariffs, service_name


logger = logging.getLogger(__name__)

FORMATTING_TAG = re.compile(r"(</?[bi]>)")
HTML_ENTITY = re.compile(r"&(?:[a-zA-Z][a-zA-Z0-9]*|#[0-9]+|#[xX][0-9a-fA-F]+);")
QUOTED_PRICE = re.compile(r"\d\s*(?:₽|руб\b)", re.IGNORECASE)
OPTION_DECLINE = re.compile(
    r"(?:нет(?:,?\s+спасибо)?|(?:нет,?\s+)?не\s+(?:надо|нуж(?:ен|на|но|ны)))[.!]?",
    re.IGNORECASE,
)
OPTION_ACCEPT = re.compile(
    r"(?:да(?:,?\s+(?:давайте|пожалуйста))?|давайте|конечно|соглас(?:ен|на)|нуж(?:ен|на|но|ны))[.!]?",
    re.IGNORECASE,
)
GUEST_COUNT_ACKNOWLEDGEMENT = re.compile(
    r"^(Поняла, \d+ человек)(?:,?\s+корпоратив)?\.", re.IGNORECASE,
)
QUESTION_LEAD_IN = re.compile(
    r"\b(?:уже достаточно для первого подбора\s*[-–—]\s*)?"
    r"главное,?\s+что (?:мне нужно знать|влияет на выбор(?: комплекта)?)"
    r"\s*[:\-–—]\s*(?:скажите,\s+)?(?=\w[^.!?\n]*\?)",
    re.IGNORECASE,
)


def telegram_html(text: str) -> str:
    if get_profile().sound_rental:
        text = GUEST_COUNT_ACKNOWLEDGEMENT.sub(r"\1.", text)
        text = QUESTION_LEAD_IN.sub("Скажите, ", text)
    # **жирный** и __жирный__
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'__(.+?)__', r'<b>\1</b>', text)
    # *курсив* и _курсив_ (не трогаем уже заменённые теги)
    text = re.sub(r'\*(.+?)\*', r'<i>\1</i>', text)
    text = re.sub(r'(?<![_a-zA-Z])_(.+?)_(?![_a-zA-Z])', r'<i>\1</i>', text)
    parts = []
    opened = []
    for part in FORMATTING_TAG.split(text):
        if part in ("<b>", "<i>"):
            opened.append(part[1])
        elif part in ("</b>", "</i>"):
            if not opened or opened[-1] != part[2]:
                continue
            opened.pop()
        else:
            part = HTML_ENTITY.sub(lambda match: unescape(match[0]), part)
            part = escape(part, quote=False)
        parts.append(part)
    parts.extend(f"</{tag}>" for tag in reversed(opened))
    return "".join(parts)


MAX_HISTORY = 40
MAX_COMPLETION_TOKENS = 1200
_client: AsyncOpenAI | None = None

DETAIL_LABELS = {
    "event": "Мероприятие",
    "date": "Дата и время",
    "venue": "Площадка",
    "guests": "Количество гостей",
    "services": "Дополнительные услуги",
    "equipment": "Оборудование и услуги",
    "budget": "Бюджет",
    "contact": "Контакт",
    "phone": "Телефон",
    "notes": "Требования и вопросы",
    "tariff": "Выбранный тариф",
    "quote": "Расчёт стоимости",
}


class Details(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event: str | None = Field(default=None, max_length=300)
    date: str | None = Field(default=None, max_length=300)
    venue: str | None = Field(default=None, max_length=300)
    guests: str | None = Field(default=None, max_length=300)
    equipment: str | None = Field(default=None, max_length=300)
    budget: str | None = Field(default=None, max_length=300)
    contact: str | None = Field(default=None, max_length=300)
    notes: str | None = Field(default=None, max_length=400)


class ServiceAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service: str = Field(max_length=150)
    choice: Literal["да", "нет", "уточнить у менеджера"]


class QuoteLine(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=120, description="Позиция с количеством и условиями.")
    amount: Decimal | None = Field(ge=0, max_digits=10, decimal_places=2, description="Сумма за позицию в рублях.")
    minimum: bool = False


def format_quote(lines: list[QuoteLine]) -> str:
    def rubles(amount: Decimal) -> str:
        return f"{amount:,.2f}".removesuffix(".00").replace(",", " ").replace(".", ",") + " ₽"

    rows = []
    amounts = []
    minimum = False
    for line in lines:
        name = " ".join(line.name.split())
        if line.amount is None:
            rows.append(f"{name} - стоимость уточнит менеджер")
        else:
            rows.append(f"{name} - {'от ' if line.minimum else ''}{rubles(line.amount)}")
            amounts.append(line.amount)
            minimum |= line.minimum
    if amounts:
        label = "Итого" if len(amounts) == len(lines) else "Сумма известных позиций"
        prefix = "от " if minimum else ""
        rows.append(f"{label} - {prefix}{rubles(sum(amounts, Decimal(0)))}")
    return "\n".join(rows)


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reply: str = Field(
        max_length=2000,
        description="Текст для клиента. Может быть пустым при отправке заявки, наличии расчёта или отдельного вопроса.",
    )
    action: Literal["consult", "submit"]
    scope: Literal["none", "current", "new"] = "none"
    details: Details = Field(default_factory=Details)
    tariff: str | None = None
    tariff_display_name: str | None = Field(default=None, max_length=300)
    quote: list[QuoteLine] | None = Field(default=None, max_length=10)
    next_question: str | None = Field(default=None, max_length=400)
    option_question: str | None = Field(default=None, max_length=400)
    option_service: str | None = None
    service_answers: list[ServiceAnswer] = Field(default_factory=list)
    offer_handoff: bool = False
    direct_request: bool = False

    def has_follow_up(self) -> bool:
        return (
            "?" in self.reply or "?" in (self.next_question or "")
            or "?" in (self.option_question or "") or self.offer_handoff
        )


def _decision_schema(*, strict: bool = False) -> dict:
    schema = Decision.model_json_schema()
    nodes = [schema]
    while nodes:
        node = nodes.pop()
        # Claude rejects these bounds and the lookaheads in Pydantic's Decimal pattern.
        # Decision.model_validate_json still enforces the original constraints.
        for keyword in ("minLength", "maxLength", "maxItems", "minimum", "pattern"):
            node.pop(keyword, None)
        if strict:
            node.pop("default", None)
            if "properties" in node:
                node["required"] = list(node["properties"])
        nodes.extend(node.get("$defs", {}).values())
        nodes.extend(node.get("properties", {}).values())
        nodes.extend(node.get("anyOf", []))
        if "items" in node:
            nodes.append(node["items"])
    return schema



def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"],
            timeout=30.0,
            max_retries=1,
        )
    return _client


def model_provider() -> str:
    provider = os.environ.get("LLM_PROVIDER", "openrouter").strip().lower()
    if provider not in ("openrouter", "chatgpt_subscription"):
        raise RuntimeError("LLM_PROVIDER должен быть openrouter или chatgpt_subscription.")
    return provider


def model_provider_name() -> str:
    return "ChatGPT (подписка)" if model_provider() == "chatgpt_subscription" else "OpenRouter"


class CompletionError(RuntimeError):
    def __init__(self, reason: str, generation_id: str | None, *, retryable: bool = True):
        super().__init__(reason)
        self.reason = reason
        self.generation_id = generation_id
        self.retryable = retryable


def _read_decision(response: ChatCompletion) -> Decision:
    generation_id = getattr(response, "id", None)
    if getattr(response, "error", None):
        raise CompletionError("provider_error", generation_id)
    if not getattr(response, "choices", None):
        raise CompletionError("no_choices", generation_id)

    choice = response.choices[0]
    finish_reason = getattr(choice, "finish_reason", None)
    if getattr(choice, "error", None) or finish_reason == "error":
        raise CompletionError("provider_error", generation_id)
    message = getattr(choice, "message", None)
    if finish_reason == "content_filter" or getattr(message, "refusal", None):
        raise CompletionError("refused", generation_id, retryable=False)
    if finish_reason == "length":
        raise CompletionError("truncated", generation_id)
    return _validate_decision(getattr(message, "content", None), generation_id)


def _validate_decision(content: str | None, generation_id: str | None) -> Decision:
    if not isinstance(content, str) or not content.strip():
        raise CompletionError("empty_content", generation_id)

    try:
        decision = Decision.model_validate_json(content)
    except ValidationError:
        raise CompletionError("invalid_decision", generation_id) from None
    if decision.action == "consult" and not (decision.reply.strip() or decision.quote or decision.has_follow_up()):
        raise CompletionError("empty_reply", generation_id)
    return decision


async def _chatgpt_decision(messages: list[dict]) -> Decision:
    token = await chatgpt.local_session.access_token()
    system, *history = messages
    instructions = "\n\n".join([
        *(part["text"] for part in system["content"]),
        "В JSON укажи все ключи схемы. Для неизменившихся или неизвестных полей внутри details "
        "укажи null. Пустую строку там используй только для очистки ранее сохранённого поля.",
    ])
    async with AsyncOpenAI(api_key=token, base_url=chatgpt.API_URL, timeout=60.0, max_retries=0) as client:
        stream = await client.responses.create(
            model=chatgpt.local_session.model,
            instructions=instructions,
            input=history,
            max_output_tokens=4096,
            text={"format": {
                "type": "json_schema", "name": "sales_decision", "strict": True,
                "schema": _decision_schema(strict=True),
            }},
            store=False,
            stream=True,
        )
        async with stream:
            async for event in stream:
                if event.type == "response.failed":
                    error = event.response.error
                    raise CompletionError(
                        error.code if error else "provider_error", event.response.id, retryable=False,
                    )
                if event.type == "response.incomplete":
                    details = event.response.incomplete_details
                    if details and details.reason == "content_filter":
                        raise CompletionError("refused", event.response.id, retryable=False)
                    raise CompletionError("truncated", event.response.id)
                if event.type == "response.refusal.done":
                    raise CompletionError("refused", None, retryable=False)
                if event.type == "response.completed":
                    return _validate_decision(event.response.output_text, event.response.id)
    raise CompletionError("stream_incomplete", None)


async def _request_decision(messages: list[dict], *, retry: bool = False) -> Decision:
    if model_provider() == "chatgpt_subscription":
        return await _chatgpt_decision(messages)
    client = _get_client()
    if retry:
        client = client.with_options(max_retries=0)
    response = await client.chat.completions.create(
        model="anthropic/claude-sonnet-4.6",
        max_completion_tokens=MAX_COMPLETION_TOKENS,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "sales_decision", "schema": _decision_schema()},
        },
        extra_body={"provider": {"require_parameters": True}},
        messages=messages,
    )
    return _read_decision(response)


def _explicit_choice(text: str, pending: str) -> tuple[str, str] | None:
    answer = text.strip().casefold().rstrip(".!")
    if pending:
        if OPTION_ACCEPT.fullmatch(answer):
            return pending, "да"
        if OPTION_DECLINE.fullmatch(answer):
            return pending, "нет"
    if not get_profile().sound_rental:
        return None
    # Only unambiguous standalone answers. Leave questions and compound replies to the model.
    match = re.fullmatch(
        r"(?:(?:да|нет|всё-таки|все-таки)[, ]+)?"
        r"(?:(?P<before>без|с|не надо|(?:не )?нуж(?:на|ен)|добавьте|уберите) )?"
        r"(?P<service>доставк(?:а|и|у|ой)|звукорежисс[её]р(?:а|ом)?|дополнительный микрофон|микрофон на стойке)"
        r"(?: (?P<after>не надо|(?:не )?нуж(?:на|ен)|добавьте|уберите))?", answer,
    )
    if match and bool(match["before"]) != bool(match["after"]):
        verb = match["before"] or match["after"]
        return service_name(match["service"]), "нет" if verb.startswith(("не ", "без", "уберите")) else "да"
    if answer == "самовывоз":
        return "доставка", "нет"
    return None


def _option_key(question: str, services: dict[str, str]) -> str:
    # Identify the question itself, not a service mentioned in the preceding quote.
    last = re.split(r"[.!\n]", question.split("?")[0])[-1]
    if re.search(r"адрес|сколько|когда|куда|во сколько|в городе|за городом|како[йме]|который час", last, re.I):
        return ""
    return service_name(last) or next((key for key in services if key.casefold() in last.casefold()), "")


def _resolve_options(decision: Decision, state: Conversation, catalog: TariffCatalog,
                     explicit: tuple[str, str] | None) -> None:
    new = decision.scope == "new"
    pending = "" if new else state.option_service or service_name(state.option_question)
    known = {} if new else state.services.copy()
    for answer in decision.service_answers:
        key = answer.service if answer.service in catalog.services else service_name(answer.service)
        if key:
            known[key] = answer.choice
    if explicit and not new:
        known[explicit[0]] = explicit[1]
    decision.service_answers = [ServiceAnswer(service=k, choice=v) for k, v in known.items()]
    if decision.action == "submit":
        unresolved = (set(catalog.services) - known.keys()) if (
            decision.tariff or (not new and state.details.get("tariff"))
        ) else set()
        if not explicit and (decision.direct_request or not unresolved):
            return
        # A service choice alone never authorizes sending a lead.
        decision.action = "consult"
        decision.scope = "new" if new else "current"
        decision.offer_handoff = True
        decision.reply = "Ваш выбор учтён."

    # Some responses put the offer in reply instead of the structured field.
    if match := re.search(r"[^.!?\n]*\?", decision.reply):
        question = match[0].strip()
        key = _option_key(question, catalog.services)
        if key or question == "Передать заявку менеджеру?":
            body = (decision.reply[:match.start()] + decision.reply[match.end():]).strip()
            if key in known and "\n\n" in decision.reply:
                prefix, _, suffix = decision.reply.rpartition("\n\n")
                if question in suffix and re.search(r"можно добавить|предлагаю|можем добавить", suffix, re.I):
                    body = prefix
            decision.reply = body or "Ваш выбор учтён."
            if not key:
                decision.offer_handoff = True
            elif key not in known and not decision.option_question and not decision.next_question:
                decision.option_question = question
                decision.option_service = key

    if decision.next_question:
        key = _option_key(decision.next_question, catalog.services)
        if key in known:
            decision.next_question = None
        elif key and not decision.option_question:
            decision.option_question = decision.next_question
            decision.option_service = key
            decision.next_question = None

    option = (decision.option_question or "").strip()
    key = _option_key(option, catalog.services) or decision.option_service or service_name(option)
    if key and key not in catalog.services:
        key = service_name(key) or key
    if key in known or (pending in known and not option):
        decision.option_question = ""
        decision.option_service = None
    elif option:
        decision.option_service = key


def _next_service(decision: Decision, state: Conversation, catalog: TariffCatalog, tariff: str | None) -> None:
    if decision.action != "consult" or not decision.offer_handoff or "?" in (decision.next_question or ""):
        return
    if "?" in (decision.option_question or "") or (
        decision.option_question is None and state.option_question and decision.scope != "new"
    ):
        return
    if not tariff and not (decision.scope != "new" and decision.tariff is None and state.details.get("tariff")):
        return
    resolved = {item.service for item in decision.service_answers}
    for key, description in catalog.services.items():
        if key not in resolved:
            decision.offer_handoff = False
            decision.option_service = key
            question = "Добавить к заказу?"
            if get_profile().sound_rental:
                question = {
                    "дополнительный микрофон": "Нужен ещё один беспроводной микрофон сверх комплекта?",
                    "микрофон на стойке": "Нужен такой микрофон для выступления с одного места?",
                    "звукорежиссёр": "Нужен специалист, который будет следить за звуком во время программы?",
                    "доставка": "Нужна доставка?",
                }.get(key, question)
            decision.option_question = f"{description.strip()} {question}"
            break


async def chat(state: Conversation, user_message: str) -> tuple[Decision, str | None]:
    profile = get_profile()
    started = perf_counter()
    tariffs = await get_tariffs()
    catalog_elapsed = perf_counter() - started
    system = f"{profile.prompt}\n\nАктуальный прайс:\n{tariffs.description}"
    pending = state.option_service or service_name(state.option_question)
    last = state.history[-1] if state.history else {}
    asked = state.option_question and last.get("role") == "assistant" and last["content"].endswith(
        telegram_html(state.option_question)
    )
    explicit = _explicit_choice(user_message, pending if asked else "")
    known = state.services.copy()
    if explicit:
        known[explicit[0]] = explicit[1]
    context = {
        "черновик": state.details if state.draft_id else None,
        "допуслуги": list(tariffs.services),
        "ещё не решено": [key for key in tariffs.services if key not in known],
        "Решения по услугам": known,
        "открытый вопрос о допуслуге": None if pending in known else state.option_question or None,
    }
    model_started = perf_counter()
    messages = [
        {"role": "system", "content": [
            {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "\n\nСохранённые данные (JSON): "
             + json.dumps(context, ensure_ascii=False)},
        ]},
        *state.history[-(MAX_HISTORY - 1):],
        {"role": "user", "content": user_message},
    ]
    try:
        decision = await _request_decision(messages)
    except CompletionError as error:
        if not error.retryable:
            raise
        logger.warning("Повтор запроса к %s: reason=%s generation_id=%s",
                       model_provider_name(), error.reason, error.generation_id)
        if error.reason == "empty_reply":
            system_message, *remaining_messages = messages
            correction = {
                "type": "text",
                "text": (
                    "В предыдущем JSON для consult не было текста, расчёта или вопроса для клиента. "
                    "Ответь на последнее сообщение клиента заново. Верни полный JSON с непустым reply "
                    "или задай конкретный вопрос со знаком вопроса в next_question или option_question. "
                    "Если показываешь расчёт, заполни quote всеми позициями."
                ),
            }
            messages = [
                {**system_message, "content": [*system_message["content"], correction]},
                *remaining_messages,
            ]
        await asyncio.sleep(0.5)
        decision = await _request_decision(messages, retry=True)

    _resolve_options(decision, state, tariffs, explicit)
    assistant_asked_question = bool(
        state.history and state.history[-1]["role"] == "assistant"
        and "?" in state.history[-1]["content"]
    )
    has_quote = bool(decision.quote) or (
        (not profile.sound_rental or "комплект" in decision.reply.casefold())
        and QUOTED_PRICE.search(decision.reply)
    )
    current_consultation = bool(
        decision.scope != "none" or state.draft_id or assistant_asked_question or has_quote
        or decision.service_answers or decision.tariff
    )
    open_option = decision.option_question is None and state.option_question and decision.scope != "new"
    needs_follow_up = (
        decision.action == "consult" and current_consultation and not state.pending_delivery
        and not open_option and not decision.has_follow_up()
    )
    if needs_follow_up:
        system_content = [
            *messages[0]["content"],
            {"type": "text", "text": (
                "Первая версия ответа оставила клиента без следующего шага. "
                "Верни полный JSON заново. Дай краткий reply и задай один "
                "конкретный вопрос в next_question или option_question, либо используй "
                "offer_handoff, если расчёт готов. Укажи scope текущего или нового "
                "черновика, сохрани известные сведения и точное название тарифа из прайса, "
                "если выбран вариант. Если показываешь расчёт заказа, заполни quote всеми позициями."
            )},
        ]
        if decision.quote:
            system_content.append({"type": "text", "text": (
                "Сохрани расчёт первой версии в quote: "
                + json.dumps([line.model_dump(mode="json") for line in decision.quote], ensure_ascii=False)
            )})
        try:
            revised = await _request_decision(
                [{**messages[0], "content": system_content}, *messages[1:]], retry=True,
            )
            if revised.scope != "new" and decision.scope != "new":
                revised.service_answers = decision.service_answers + revised.service_answers
                revised.details = decision.details.model_copy(update=revised.details.model_dump(exclude_none=True))
                if revised.tariff is None:
                    revised.tariff = decision.tariff
                    revised.tariff_display_name = decision.tariff_display_name
            _resolve_options(revised, state, tariffs, explicit)
            if revised.action == "consult" and revised.has_follow_up():
                decision = revised
                if decision.scope == "none":
                    decision.scope = "current"
        except (APIError, CompletionError, chatgpt.SessionError) as error:
            logger.warning("Не удалось дополнить ответ следующим вопросом: %s", type(error).__name__)

    logger.info("Ответ модели за %.2f с, получение прайса за %.2f с",
                perf_counter() - model_started, catalog_elapsed)
    tariff = None
    if decision.tariff:
        tariff = next(
            (name for name in tariffs.names if name.casefold() == decision.tariff.strip().casefold()),
            None,
        )
    if decision.action == "consult" and decision.scope == "none" and (
        current_consultation or tariff or decision.option_question or decision.offer_handoff
    ):
        decision.scope = "current"
    if needs_follow_up and not decision.has_follow_up():
        saved_tariff = decision.tariff is None and decision.scope == "current" and state.details.get("tariff")
        if tariff or saved_tariff:
            decision.offer_handoff = True
        elif has_quote:
            decision.next_question = "Подходит такой комплект?" if profile.sound_rental else "Подходит этот вариант?"
        else:
            decision.next_question = "Что ещё нужно учесть в заказе?"
    if decision.action == "consult" and not decision.has_follow_up() and not open_option and not state.pending_delivery:
        if "менеджер" in decision.reply.casefold():
            decision.offer_handoff = True
            decision.scope = "current"
        else:
            decision.next_question = (
                "Для какого мероприятия подбираете звук?" if profile.sound_rental else "Что вас интересует?"
            )
    _next_service(decision, state, tariffs, tariff)
    return decision, tariff


def remember(state: Conversation, user_message: str, reply: str) -> None:
    state.history.extend([{"role": "user", "content": user_message}, {"role": "assistant", "content": reply}])
    del state.history[:-MAX_HISTORY]
