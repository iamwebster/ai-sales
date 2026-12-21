import asyncio
import json
import os
import subprocess
import sys
import threading
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
from aiogram import Bot, Dispatcher
from aiogram.exceptions import TelegramBadRequest, TelegramNetworkError, TelegramRetryAfter
from aiogram.methods import AnswerCallbackQuery, GetFile, SendChatAction, SendMessage
from aiogram.types import Update
from openai import AsyncOpenAI
from requests.exceptions import Timeout

import main
from bot import dialog, handlers, sheets
from bot.profile import get_profile
from bot.storage import Conversation, Store


def model_response(**decision):
    decision.setdefault("reply", "")
    return SimpleNamespace(choices=[
        SimpleNamespace(message=SimpleNamespace(content=json.dumps(decision, ensure_ascii=False))),
    ])


def model_client(create):
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    client.with_options = Mock(return_value=client)
    return client


class DialogTests(unittest.IsolatedAsyncioTestCase):
    def test_custom_profile_requires_a_welcome_file(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, BOT_PROFILE_DIR=directory):
            (Path(directory) / "prompt.md").write_text("Консультируй по прайсу.", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "welcome.txt"):
                get_profile()

    async def test_sdk_retries_a_connection_failure_and_dialog_retries_an_embedded_error(self):
        requests = []

        def respond(request):
            requests.append(json.loads(request.content))
            if len(requests) == 1:
                raise httpx.ConnectError("simulated", request=request)
            if len(requests) == 2:
                return httpx.Response(200, json={
                    "id": "gen-failed", "error": {"code": 502, "message": "simulated"},
                })
            return httpx.Response(200, json={
                "id": "gen-test", "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": '{"action":"consult","reply":"Поняла, 25 человек."}'},
                }],
            })

        transport = httpx.MockTransport(respond)
        async with AsyncOpenAI(
            api_key="test", base_url="https://openrouter.ai/api/v1", max_retries=1,
            http_client=httpx.AsyncClient(transport=transport),
        ) as client:
            with (
                patch.object(dialog, "_get_client", return_value=client),
                patch.object(dialog, "get_tariffs", return_value=sheets.TariffCatalog("", ())),
            ):
                decision, _ = await dialog.chat(Conversation(), "Здравствуйте, 25")

        self.assertEqual(decision.reply, "Поняла, 25 человек.")
        self.assertEqual(len(requests), 3)
        self.assertEqual(requests[1:], requests[:1] * 2)

    async def test_model_returns_structured_intent_and_checks_tariff(self):
        catalog = sheets.TariffCatalog("Тариф: R&D <Plus>", ("R&D <Plus>",))
        create = AsyncMock(side_effect=[
            model_response(action="submit", scope="current", tariff="r&d <plus>"),
            model_response(action="submit", scope="current", tariff="Другой"),
        ])
        with (
            patch.object(dialog, "get_tariffs", return_value=catalog),
            patch.object(dialog, "_get_client", return_value=model_client(create)),
        ):
            decision, tariff = await dialog.chat(Conversation(), "Выбираю тариф")
            self.assertEqual(decision.action, "submit")
            self.assertEqual(tariff, "R&D <Plus>")
            _, unknown = await dialog.chat(Conversation(), "Другой")
            self.assertIsNone(unknown)

    async def test_failed_model_call_preserves_context_and_requests_are_bounded(self):
        catalog = sheets.TariffCatalog("Тариф: Бизнес", ("Бизнес",))
        create = AsyncMock(side_effect=RuntimeError("Модель недоступна"))
        state = Conversation(details={"date": "25 января"})
        state.draft_id = "draft"
        for turn in range(30):
            dialog.remember(state, f"Сообщение {turn}", f"Ответ {turn}")
        before = state.history.copy()

        with (
            patch.object(dialog, "get_tariffs", return_value=catalog),
            patch.object(dialog, "_get_client", return_value=model_client(create)),
        ):
            with self.assertRaises(RuntimeError):
                await dialog.chat(state, "Вопрос")

        self.assertEqual(len(state.history), 40)
        self.assertEqual(state.history, before)
        messages = create.await_args.kwargs["messages"]
        schema = create.await_args.kwargs["response_format"]["json_schema"]["schema"]
        self.assertIn("reply", schema["required"])
        self.assertNotIn("maxLength", schema["properties"]["reply"])
        quote = schema["properties"]["quote"]["anyOf"][0]
        self.assertNotIn("maxItems", quote)
        amount = schema["$defs"]["QuoteLine"]["properties"]["amount"]["anyOf"]
        self.assertEqual(amount, [{"type": "number"}, {"type": "string"}, {"type": "null"}])
        self.assertEqual(len(messages), dialog.MAX_HISTORY + 1)
        shared, private = messages[0]["content"]
        self.assertEqual(shared["cache_control"], {"type": "ephemeral"})
        self.assertIn("Тариф: Бизнес", shared["text"])
        self.assertNotIn("25 января", shared["text"])
        self.assertIn("25 января", private["text"])
        self.assertNotIn("cache_control", private)
        self.assertEqual(messages[-1]["content"], "Вопрос")

    def test_telegram_html_escapes_text_and_keeps_supported_formatting(self):
        self.assertEqual(
            dialog.telegram_html("**R&D** <i>5 < 10 &amp; &notable <unknown>"),
            "<b>R&amp;D</b> <i>5 &lt; 10 &amp; &amp;notable &lt;unknown&gt;</i>",
        )

    def test_telegram_html_removes_the_lead_in_from_a_direct_question(self):
        self.assertEqual(
            dialog.telegram_html(
                "Поняла, 45 человек корпоратив. Главное, что влияет на выбор - "
                "будут ли танцы или только ведущий с фоновой музыкой?"
            ),
            "Поняла, 45 человек. Скажите, будут ли танцы или только ведущий с фоновой музыкой?",
        )


class StorageTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {
            "BOT_DB_PATH": str(Path(directory) / "test.sqlite3"), "GROUP_ID": "-123",
        }))


class CatalogTests(unittest.IsolatedAsyncioTestCase):
    async def test_cold_catalog_retries_a_transient_failure(self):
        catalog = sheets.TariffCatalog("Тариф Старт", ("Старт",))
        with (
            patch.object(sheets, "_cache", None),
            patch.object(sheets, "_refresh_at", 0),
            patch.object(sheets, "_refresh_lock", asyncio.Lock()),
            patch.object(sheets, "_read_tariffs", side_effect=[Timeout(), catalog]) as read,
            patch.object(sheets.asyncio, "sleep", new_callable=AsyncMock),
            self.assertLogs(sheets.logger, level="WARNING") as logs,
        ):
            self.assertIs(await sheets.get_tariffs(), catalog)
        self.assertEqual(read.call_count, 2)
        self.assertIn("retry=True", logs.output[0])

    async def test_refresh_runs_off_loop_and_preserves_zero_and_stale_catalog(self):
        loop_thread = threading.get_ident()
        threads = []

        def get_records(**_):
            threads.append(threading.get_ident())
            return [{"Цена": 0, "Тариф": "Старт", "Включено": False, "Пусто": ""}]

        worksheet = SimpleNamespace(get_all_records=get_records)
        client = SimpleNamespace(open_by_key=Mock(return_value=SimpleNamespace(
            id="test", sheet1=worksheet,
        )))
        clock = SimpleNamespace(monotonic=lambda: 100.0)
        with (
            patch.dict(os.environ, GOOGLE_SHEETS_ID="test"),
            patch.object(sheets, "_get_client", return_value=client),
            patch.object(sheets, "_spreadsheet", None),
            patch.object(sheets, "_cache", None),
            patch.object(sheets, "_refresh_at", 0),
            patch.object(sheets, "_refresh_lock", asyncio.Lock()),
            patch.object(sheets, "time", clock),
        ):
            first, second = await asyncio.gather(sheets.get_tariffs(), sheets.get_tariffs())
            self.assertIs(first, second)
            self.assertEqual(len(threads), 1)
            self.assertNotEqual(threads[0], loop_thread)
            self.assertEqual(first.names, ("Старт",))
            self.assertEqual(first.description, "Цена: 0 | Тариф: Старт | Включено: False")

            clock.monotonic = lambda: 3699.0
            self.assertIs(await sheets.get_tariffs(), first)
            self.assertEqual(len(threads), 1)

            clock.monotonic = lambda: 3700.0
            worksheet.get_all_records = Mock(side_effect=OSError("Google Sheets недоступен"))
            with self.assertLogs(sheets.logger, level="WARNING"):
                self.assertIs(await sheets.get_tariffs(), first)
            self.assertIs(await sheets.get_tariffs(), first)
            worksheet.get_all_records.assert_called_once()
            client.open_by_key.assert_called_once_with("test")

    async def test_forced_refresh_replaces_fresh_catalog_and_reports_failures(self):
        previous = sheets.TariffCatalog("Тариф: Старт", ("Старт",))
        current = sheets.TariffCatalog("Тариф: Бизнес", ("Бизнес",))
        clock = SimpleNamespace(monotonic=lambda: 100.0)
        with (
            patch.object(sheets, "_cache", previous),
            patch.object(sheets, "_refresh_at", 200),
            patch.object(sheets, "_refresh_lock", asyncio.Lock()),
            patch.object(sheets, "time", clock),
            patch.object(sheets, "_read_tariffs", side_effect=[current, Timeout()]) as read,
        ):
            self.assertIs(await sheets.get_tariffs(force_refresh=True), current)
            self.assertEqual(sheets._refresh_at, 3700)
            self.assertIs(await sheets.get_tariffs(), current)

            with self.assertLogs(sheets.logger, level="WARNING"), self.assertRaises(Timeout):
                await sheets.get_tariffs(force_refresh=True)
            self.assertIs(await sheets.get_tariffs(), current)
        self.assertEqual(read.call_count, 2)

    async def test_concurrent_call_uses_previous_catalog_during_refresh(self):
        started = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        previous = sheets.TariffCatalog("Тариф: Старт", ("Старт",))
        current = sheets.TariffCatalog("Тариф: Бизнес", ("Бизнес",))

        def refresh():
            loop.call_soon_threadsafe(started.set)
            if not release.wait(timeout=2):
                raise TimeoutError
            return current

        with (
            patch.object(sheets, "_cache", previous),
            patch.object(sheets, "_refresh_at", 0),
            patch.object(sheets, "_refresh_lock", asyncio.Lock()),
            patch.object(sheets, "_read_tariffs", side_effect=refresh) as read,
        ):
            updating = asyncio.create_task(sheets.get_tariffs())
            try:
                await asyncio.wait_for(started.wait(), 1)
                self.assertIs(await asyncio.wait_for(sheets.get_tariffs(), 1), previous)
            finally:
                release.set()
                self.assertIs(await updating, current)
            self.assertIs(await sheets.get_tariffs(), current)
        read.assert_called_once()


class DeliveryTests(StorageTestCase):
    def setUp(self):
        super().setUp()
        self.create = AsyncMock()
        self.send = AsyncMock()
        self.answer = AsyncMock()
        self.enterContext(patch.object(dialog, "_get_client", return_value=model_client(self.create)))
        self.enterContext(patch.object(
            dialog, "get_tariffs", return_value=sheets.TariffCatalog("Тариф Бизнес", ("Бизнес",)),
        ))

    async def respond(self, message_id, text, user_id=7, *, contact=None, username=None):
        message = SimpleNamespace(
            message_id=message_id,
            from_user=SimpleNamespace(id=user_id, full_name="Анна <R&D>", username=username),
            contact=contact,
            bot=SimpleNamespace(send_message=self.send),
            answer=self.answer,
        )
        if contact is not None:
            await handlers.handle_contact(message)
        else:
            await handlers._respond(message, text)

    async def test_example_profiles_send_their_own_fields_to_manager(self):
        for user, (profile, field, label) in enumerate([
            ("websites", "event", "Цель сайта"),
            ("kitchens", "guests", "Погонные метры"),
            ("freight", "venue", "Маршрут"),
            ("sound-rental", "guests", "Количество гостей"),
            ("template", "equipment", "Состав заказа"),
        ], 1):
            with self.subTest(profile=profile), patch.dict(
                os.environ, BOT_PROFILE_DIR=f"profiles/{profile}", BOT_PRICE_FILE="prices.csv", GOOGLE_SHEETS_ID="",
            ):
                catalog = sheets._read_tariffs()
                self.assertTrue(catalog.services)
                self.create.return_value = model_response(
                    action="submit", scope="current", direct_request=True, details={field: "Тест"},
                    tariff=catalog.names[0],
                )
                with patch.object(dialog, "get_tariffs", return_value=catalog):
                    await self.respond(1, "Передайте менеджеру. Телефон +79991234567", user_id=user)
                messages = self.create.await_args.kwargs["messages"]
                system = messages[0]["content"][0]["text"]
                self.assertIn(get_profile().prompt, system)
                self.assertIn(catalog.names[0], system)
                self.assertEqual(get_profile().sound_rental, profile == "sound-rental")
                self.assertIn(f"<b>{label}:</b> Тест", self.send.await_args.args[1])
                self.assertIsNotNone(Store().load(user).submitted_id)

    async def test_voice_disabled_does_not_download_audio(self):
        message = SimpleNamespace(from_user=SimpleNamespace(id=7), answer=self.answer, bot=AsyncMock())
        with patch.dict(os.environ, GROQ_API_KEY=""):
            await handlers.handle_voice(message)
        message.bot.get_file.assert_not_called()
        self.assertIn("отключены", self.answer.await_args.args[0])

    async def test_custom_profile_uses_its_greeting_prompt_and_catalog(self):
        welcome = "Химчистка мебели & ковров. Сколько предметов нужно почистить?"
        prompt = "Подбирай химчистку мебели. Фигурные скобки {дословно}."
        rows = [
            {"Категория": "Услуга", "Позиция": "Химчистка стула", "Цена, ₽": "500"},
            {"Категория": "Доплата", "Позиция": "Доставка на дом", "Цена, ₽": "1000"},
        ]
        sheet = SimpleNamespace(id="test", sheet1=SimpleNamespace(get_all_records=Mock(return_value=rows)))
        message = SimpleNamespace(chat=SimpleNamespace(id=7), from_user=SimpleNamespace(id=7), answer=self.answer)
        self.create.side_effect = [
            model_response(
                action="consult", scope="current", details={"notes": "Химчистка четырёх стульев"},
                tariff="Химчистка стула", quote=[{"name": "Химчистка, 4 стула", "amount": 2000}],
                offer_handoff=True,
            ),
            model_response(action="consult", scope="current", offer_handoff=True),
        ]
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, BOT_PROFILE_DIR=directory, GOOGLE_SHEETS_ID="test"),
            patch.object(sheets, "_spreadsheet", sheet),
        ):
            (Path(directory) / "prompt.md").write_text(prompt, encoding="utf-8")
            (Path(directory) / "welcome.txt").write_text(welcome, encoding="utf-8")
            catalog = sheets._read_tariffs()
            self.assertEqual(list(catalog.services), ["Доставка на дом"])
            with patch.object(dialog, "get_tariffs", return_value=catalog):
                await handlers.start(message)
                self.assertEqual(self.answer.await_args.args[0], welcome)
                self.assertIsNone(self.answer.await_args.kwargs["parse_mode"])
                await self.respond(1, "4")
                messages = self.create.await_args.kwargs["messages"]
                system = messages[0]["content"][0]["text"]
                self.assertIn(prompt, system)
                self.assertIn("Химчистка стула", system)
                self.assertNotIn("микрофон", system)
                self.assertEqual(messages[1], {"role": "assistant", "content": welcome})
                self.assertIn("Доставка на дом - 1000 ₽. Добавить к заказу?", self.answer.await_args.args[0])
                self.assertNotIn("guests", Store().load(7).details)

                await self.respond(2, "Нет")
                self.assertEqual(Store().load(7).services, {"Доставка на дом": "нет"})
                await self.respond(3, "Да")
                await self.respond(4, "+79991234567")
                self.send.assert_awaited_once()
                self.assertIn("Химчистка, 4 стула - 2 000 ₽", self.send.await_args.args[1])

                number = Store().load(7).submitted_id
                callback = SimpleNamespace(
                    data=f"{handlers.NEW_REQUEST}{number}", from_user=message.from_user,
                    message=message, answer=AsyncMock(),
                )
                await handlers.new_request(callback)
                self.assertEqual(self.answer.await_args.args[0], welcome)
                self.assertEqual(Store().load(7).history, [{"role": "assistant", "content": welcome}])

    async def test_pickup_question_waits_for_phone_and_sends_after_manual_entry(self):
        self.create.side_effect = [
            model_response(action="consult", reply="Могу уточнить самовывоз у менеджера."),
            model_response(action="submit", details={
                "contact": "+79990000000", "notes": "Можно ли забрать оборудование самовывозом?",
            }),
            model_response(action="consult", reply="Для связи нужен номер телефона."),
        ]
        await self.respond(1, "Есть ли самовывоз?", username="anna")
        await self.respond(2, "Давайте", username="anna")
        self.assertEqual(self.answer.await_args.args, (handlers.ASK_PHONE,))
        button = self.answer.await_args.kwargs["reply_markup"].keyboard[0][0]
        self.assertTrue(button.request_contact)
        await self.respond(3, "@anna", username="anna")
        self.send.assert_not_awaited()
        self.assertEqual(Store().recent(7, None, None), [])
        self.assertIsNotNone(Store().load(7).pending_delivery)

        await self.respond(4, "+7 (999) 123-45-67", username="anna")
        await self.respond(4, "+7 (999) 123-45-67", username="anna")
        self.send.assert_awaited_once()
        notice = self.send.await_args.args[1]
        self.assertIn("<b>Телефон:</b> +79991234567", notice)
        self.assertNotIn("+79990000000", notice)
        self.assertIn("самовывозом", notice)
        self.assertEqual(self.answer.await_args.args[0], "Заявка №1 передана менеджеру.")
        self.assertEqual(self.answer.await_args.kwargs["reply_markup"].inline_keyboard[0][0].text, "Новая заявка")
        self.assertIsNone(Store().load(7).pending_delivery)

    async def test_only_own_telegram_contact_completes_pending_delivery(self):
        self.create.return_value = model_response(action="submit", scope="current")
        await self.respond(1, "Передайте вопрос менеджеру")
        await self.respond(2, "", contact=SimpleNamespace(user_id=8, phone_number="79991112233"))
        self.send.assert_not_awaited()
        await self.respond(3, "", contact=SimpleNamespace(user_id=7, phone_number="79991234567"))
        self.create.assert_awaited_once()
        self.send.assert_awaited_once()
        self.assertIn("<b>Телефон:</b> +79991234567", self.send.await_args.args[1])

    async def test_equipment_revision_keeps_open_option_and_yes_sends_current_quote(self):
        tariff = "Корпоратив с танцами"
        display_name = "Комплект для квиза и танцев"
        option_question = "Нужен ли специалист по звуку за 7 000 ₽?"
        duration_reply = "Да, аренда комплекта действует до 6 часов."
        base = {"name": f"{display_name} до 6 часов", "amount": 16000}
        microphone = {"name": "Дополнительный микрофон, 1 шт.", "amount": 1500}
        engineer = {"name": "Специалист по звуку", "amount": 7000}
        self.create.side_effect = [
            model_response(
                action="consult", scope="current", details={"event": "Корпоратив", "guests": "45"},
                reply="Будет ведущий, танцы или фоновая музыка?",
            ),
            model_response(
                action="consult", tariff=tariff, tariff_display_name=display_name,
                details={"equipment": "Квиз с ведущим и танцы, 5 часов"},
                quote=[base],
                option_question=option_question,
            ),
            model_response(
                action="consult", scope="current", details={"date": "Суббота"},
                reply=duration_reply,
            ),
            model_response(
                action="consult", scope="current", offer_handoff=True,
                details={"equipment": "Квиз с ведущим и танцы, 5 часов, 3 микрофона"},
                quote=[base, microphone],
            ),
            model_response(
                action="consult", scope="current", option_question="", offer_handoff=True,
                details={"equipment": "Квиз с ведущим и танцы, 5 часов, 3 микрофона, со специалистом"},
                quote=[base, microphone, engineer],
            ),
        ]
        with patch.object(dialog, "get_tariffs", return_value=sheets.TariffCatalog(
            f"Тариф: {tariff}", (tariff,),
        )):
            await self.respond(1, "Здравствуйте! У нас корпоратив на 45 человек.")
            await self.respond(2, "Будем в зале пять часов. Сначала квиз с ведущим, потом танцы.")
            self.assertTrue(self.answer.await_args.args[0].endswith(option_question))

            await self.respond(3, "Мероприятие в субботу. Аренда точно до 6 часов?")
            self.assertEqual(self.answer.await_args.args[0], f"{duration_reply}\n\n{option_question}")
            self.assertEqual(Store().load(7).option_question, option_question)

            await self.respond(4, "Нам надо 3 микрофона")
            self.assertIn("17 500 ₽", self.answer.await_args.args[0])
            self.assertTrue(self.answer.await_args.args[0].endswith(option_question))
            self.assertNotIn(handlers.OFFER_HANDOFF, self.answer.await_args.args[0])

            await self.respond(5, "Да")
            quote = (
                f"{display_name} до 6 часов - 16 000 ₽\n"
                "Дополнительный микрофон, 1 шт. - 1 500 ₽\n"
                "Специалист по звуку - 7 000 ₽\n"
                "Итого - 24 500 ₽"
            )
            self.assertEqual(self.answer.await_args.args[0], f"{quote}\n\n{handlers.OFFER_HANDOFF}")

            await self.respond(6, "Да")
            self.assertEqual(self.answer.await_args.args[0], handlers.ASK_PHONE)
            self.assertEqual(self.create.await_count, 5)
            self.send.assert_not_awaited()

            await self.respond(7, "+79991234567")

        self.send.assert_awaited_once()
        notice = self.send.await_args.args[1]
        self.assertIn(f"{display_name} ({tariff})", notice)
        self.assertIn("3 микрофона, со специалистом", notice)
        self.assertIn(f"<b>Расчёт стоимости</b>\n{quote}", notice)
        self.assertEqual(Store().recent(7, None, None)[0].details["quote"], quote)
        self.assertEqual(self.answer.await_args.args[0], "Заявка №1 передана менеджеру.")

    async def test_handoff_keeps_open_ended_prices_and_unknown_costs(self):
        self.create.return_value = model_response(
            action="consult", scope="current", tariff="Бизнес", offer_handoff=True,
            quote=[
                {"name": "Комплект <Бизнес>", "amount": "6000.50", "minimum": True},
                {"name": "Доставка за город", "amount": None},
            ],
        )
        await self.respond(1, "Подойдёт комплект Бизнес с доставкой?")
        quote = (
            "Комплект &lt;Бизнес&gt; - от 6 000,50 ₽\n"
            "Доставка за город - стоимость уточнит менеджер\n"
            "Сумма известных позиций - от 6 000,50 ₽"
        )
        self.assertIn(quote, self.answer.await_args.args[0])
        await self.respond(2, "Да")
        await self.respond(3, "+79991234567")
        self.assertIn(quote, self.send.await_args.args[1])

    async def test_ready_quote_offers_handoff_and_then_waits_for_new_request(self):
        quote = "Комплект «Бизнес» стоит 6 000 ₽ за аренду до 6 часов."
        self.create.return_value = model_response(
            action="consult", scope="current", tariff="Бизнес", reply=quote, offer_handoff=True,
        )
        await self.respond(1, "Сколько стоит комплект «Бизнес» для презентации на 25 гостей?")
        self.assertEqual(self.answer.await_args.args[0], f"{quote}\n\n{handlers.OFFER_HANDOFF}")
        await self.respond(2, "Да")
        self.assertEqual(self.answer.await_args.args[0], handlers.ASK_PHONE)
        await self.respond(3, "+79991234567")
        self.send.assert_awaited_once()
        await self.respond(4, "В заявке №1 доставка указана отдельно?")
        self.assertIn("Заявка №1 уже передана менеджеру.", self.answer.await_args.args[0])
        self.create.assert_awaited_once()

    async def test_quote_without_a_question_is_revised_before_sending(self):
        tariff = "Корпоратив с танцами"
        question = "Нужен звукорежиссёр для микрофонов и музыки за 7 000 ₽?"
        quote = f"Подойдёт «{tariff}»: два микрофона и сабвуфер, 16 000 ₽ до 6 часов."
        prior_question = "Поняла, 45 человек. Будут ли танцы?"
        Store().save(7, Conversation(history=[
            {"role": "user", "content": "У нас корпоратив на 45 человек."},
            {"role": "assistant", "content": prior_question},
        ]))
        self.create.side_effect = [
            model_response(
                action="consult",
                reply=f"{quote}\n\nПри необходимости можно добавить звукорежиссёра за 7 000 ₽.",
            ),
            model_response(
                action="consult", scope="current", tariff=tariff, reply=quote, option_question=question,
                details={"event": "Корпоратив", "guests": "45", "equipment": "Квиз и танцы, 5 часов"},
            ),
        ]
        with patch.object(dialog, "get_tariffs", return_value=sheets.TariffCatalog(tariff, (tariff,))):
            await self.respond(1, "Будем в зале пять часов. Сначала квиз с ведущим, потом танцы.")

        self.assertEqual(self.create.await_count, 2)
        self.answer.assert_awaited_once_with(f"{quote}\n\n{question}")
        state = Store().load(7)
        self.assertEqual(state.details["tariff"], tariff)
        self.assertEqual(state.option_question, question)
        self.assertEqual(state.history[1]["content"], prior_question)
        self.send.assert_not_awaited()

    async def test_quote_gets_a_follow_up_when_both_model_responses_omit_it(self):
        Store().save(7, Conversation(history=[
            {"role": "user", "content": "Корпоратив на 45 человек, в зале, на пять часов."},
            {"role": "assistant", "content": "Нужна доставка с подключением и вывозом за 4 500 ₽?"},
        ]))
        quote = "Комплект, два дополнительных микрофона и доставка - 23 500 ₽ до 6 часов."
        self.create.return_value = model_response(action="consult", reply=quote)

        await self.respond(1, "Да")

        self.assertEqual(self.create.await_count, 2)
        self.answer.assert_awaited_once_with(f"{quote}\n\nПодходит такой комплект?")
        messages = self.create.await_args.kwargs["messages"]
        self.assertIn("Корпоратив на 45 человек", messages[-3]["content"])
        self.assertIn("Нужна доставка", messages[-2]["content"])
        self.assertIsNotNone(Store().load(7).draft_id)
        self.send.assert_not_awaited()

    async def test_returning_customer_can_consult_and_open_a_new_request(self):
        store = Store()
        state = Conversation(history=[{"role": "assistant", "content": get_profile().welcome}])
        old_lead = store.prepare(7, 90, state, {"event": "Свадьба", "phone": "+79990000000"})
        store.finish(7, old_lead, "sent", state)
        opening = (
            "Поняла, 45 человек, корпоратив. Уже достаточно для первого подбора - "
            "главное, что мне нужно знать: будут ли танцы или только ведущий с фоновой музыкой?"
        )
        quote = (
            "Для квиза и танцев на 45 человек в зале подойдёт комплект с сабвуфером: "
            "2 колонки, 1 сабвуфер, 2 микрофона и пульт. Стоимость - 16 000 ₽."
        )
        self.create.side_effect = [
            model_response(action="consult", reply=opening),
            model_response(action="consult", reply=quote),
            model_response(action="consult", reply=quote),
            model_response(
                action="consult", scope="current", tariff="Бизнес", offer_handoff=True,
                reply="Зафиксировала комплект за 16 000 ₽.",
                details={"event": "Корпоратив", "guests": "45", "equipment": "Квиз и танцы, 5 часов"},
            ),
        ]

        await self.respond(1, "У нас корпоратив на 45 человек. Что вам нужно узнать?")
        self.assertEqual(
            self.answer.await_args.args[0],
            "Поняла, 45 человек. Скажите, будут ли танцы или только ведущий с фоновой музыкой?",
        )
        await self.respond(2, "Будем в зале, часов пять. Сначала квиз с ведущим, а потом танцы.")
        self.assertEqual(self.answer.await_args.args[0], f"{quote}\n\nПодходит такой комплект?")
        self.assertIsNotNone(store.load(7).draft_id)

        await self.respond(3, "Да, подходит")
        self.assertTrue(self.answer.await_args.args[0].endswith(handlers.OFFER_HANDOFF))
        await self.respond(4, "Да")
        self.assertEqual(self.answer.await_args.args[0], handlers.ASK_PHONE)
        self.send.assert_not_awaited()
        await self.respond(5, "+79991234567")
        self.send.assert_awaited_once()
        new_lead, original = store.recent(7, None, None)
        self.assertEqual((new_lead.details["event"], original.details["event"]), ("Корпоратив", "Свадьба"))

    async def test_active_draft_keeps_a_follow_up_even_with_older_requests(self):
        store = Store()
        state = Conversation()
        old_lead = store.prepare(7, 90, state, {"event": "Свадьба", "phone": "+79990000000"})
        store.finish(7, old_lead, "sent", state)
        state.start_draft()
        state.history = [{"role": "assistant", "content": "Сколько микрофонов вам нужно?"}]
        store.save(7, state)

        quote = "Комплект - 16 000 ₽. Дополнительный микрофон - 1 500 ₽. Итого - 17 500 ₽."
        self.create.return_value = model_response(
            action="consult", reply=quote, details={"equipment": "3 микрофона"},
        )
        await self.respond(1, "Нужно три микрофона")
        self.assertEqual(self.create.await_count, 2)
        self.answer.assert_awaited_once_with(f"{quote}\n\nПодходит такой комплект?")
        self.assertEqual(store.load(7).details["equipment"], "3 микрофона")

        acknowledgement = "Поняла, мероприятие в субботу."
        self.create.return_value = model_response(action="consult", reply=acknowledgement)
        await self.respond(2, "Мероприятие в субботу")
        self.assertEqual(self.create.await_count, 4)
        self.assertEqual(
            self.answer.await_args.args[0], f"{acknowledgement}\n\nЧто ещё нужно учесть в заказе?",
        )

        self.assertNotIn("Свадьба", self.create.await_args.kwargs["messages"][0]["content"][1]["text"])
        self.send.assert_not_awaited()

    async def test_guest_count_acknowledgement_and_next_question_share_one_paragraph(self):
        self.create.return_value = model_response(
            action="consult", scope="current", reply="Поняла, 45 человек.",
            next_question="Скажите, будут ли танцы или только ведущий с фоновой музыкой?",
            details={"event": "Корпоратив", "guests": "45"},
        )

        await self.respond(1, "У нас корпоратив на 45 человек.")

        self.answer.assert_awaited_once_with(
            "Поняла, 45 человек. Скажите, будут ли танцы или только ведущий с фоновой музыкой?",
        )

    async def test_delivery_answer_closes_rephrased_question_and_keeps_quote(self):
        question = "Доставку, подключение и вывоз по городу можно добавить за 4 500 ₽. Нужна доставка?"
        for user_id, text, choice, total in [
            (7, "доставка нужна", "да", "22 000"),
            (8, "доставка не нужна", "нет", "17 500"),
            (9, "Без доставки", "нет", "17 500"),
        ]:
            with self.subTest(text=text):
                self.create.side_effect = [
                    model_response(action="consult", scope="current", tariff="Бизнес",
                                   reply="Итого 17 500 ₽.", option_question=question),
                    model_response(action="consult", reply=f"Итого {total} ₽.",
                                   option_question="Добавить доставку?", offer_handoff=True),
                ]
                await self.respond(1, "Три микрофона, без звукорежиссёра", user_id)
                await self.respond(2, text, user_id)
                self.assertEqual(self.answer.await_args.args[0], f"Итого {total} ₽.\n\n{handlers.OFFER_HANDOFF}")
                saved = Store().load(user_id)
                self.assertEqual(saved.services, {"доставка": choice})
                self.assertFalse(saved.option_question)
                self.assertFalse(saved.option_service)

    async def test_catalog_options_survive_followups_change_and_submission(self):
        rows = [
            {"Категория": category, "Позиция": name, "Цена, ₽": price}
            for category, name, price in [
                ("Комплект", "Бизнес", "16000"),
                ("Доплата", "Дополнительный беспроводной микрофон", "1500"),
                ("Доплата", "Микрофон на стойке", "1000"),
                ("Доплата", "Доставка, подключение и вывоз по городу", "4500"),
                ("Доплата", "Доставка за город", ""),
                ("Доплата", "Звукорежиссёр", "7000"),
                ("Доплата", "Дополнительный час звукорежиссёра", "1000"),
                ("Доплата", "Аренда аппаратуры дольше 6 часов", ""),
            ]
        ]
        sheet = SimpleNamespace(id="test", sheet1=SimpleNamespace(get_all_records=Mock(return_value=rows)))
        with patch.dict(os.environ, GOOGLE_SHEETS_ID="test"), patch.object(sheets, "_spreadsheet", sheet):
            catalog = sheets._read_tariffs()
        self.assertEqual(catalog.names, ("Бизнес",))
        self.assertEqual(set(catalog.services), {
            "дополнительный микрофон", "микрофон на стойке", "звукорежиссёр", "доставка",
        })
        self.create.side_effect = [
            model_response(action="consult", scope="current", tariff="Бизнес", reply="Итого 17 500 ₽.",
                           offer_handoff=True, service_answers=[
                               {"service": "дополнительный микрофон", "choice": "да"},
                               {"service": "звукорежиссёр", "choice": "нет"},
                           ]),
            model_response(action="submit", scope="current"),
            model_response(action="consult", reply="Итого 17 500 ₽.", offer_handoff=True),
            model_response(action="consult", reply="Уточню стоимость.", next_question="Какой адрес доставки?"),
            model_response(action="consult", reply="Итого 22 000 ₽.\n\nНужен звукорежиссёр?", offer_handoff=True),
        ]
        with patch.object(dialog, "get_tariffs", return_value=catalog):
            await self.respond(1, "Корпоратив, нужен дополнительный микрофон, без звукорежиссёра")
            self.assertIn("Микрофон на стойке", self.answer.await_args.args[0])
            await self.respond(2, "Нет")
            self.assertEqual(Store().load(7).option_service, "доставка")
            await self.respond(3, "не нужна")
            self.assertTrue(self.answer.await_args.args[0].endswith(handlers.OFFER_HANDOFF))
            await self.respond(4, "всё-таки нужна доставка")
            self.assertTrue(self.answer.await_args.args[0].endswith("Какой адрес доставки?"))
            await self.respond(5, "В городе, Ленина 5")
            self.assertEqual(self.answer.await_args.args[0], f"Итого 22 000 ₽.\n\n{handlers.OFFER_HANDOFF}")
            await self.respond(6, "Да")
            self.assertEqual(self.answer.await_args.args[0], handlers.ASK_PHONE)
            await self.respond(7, "+79991234567")
        self.send.assert_awaited_once()
        self.assertIn("доставка - да", self.send.await_args.args[1])
        self.assertIn("звукорежиссёр - нет", self.send.await_args.args[1])
        self.assertEqual(Store().load(7).services, {})

    async def test_named_choice_survives_history_limit_and_does_not_authorize_submission(self):
        state = Conversation()
        state.start_draft()
        state.details = {"tariff": "Бизнес", "phone": "+79991234567"}
        Store().save(7, state)
        self.create.side_effect = [
            model_response(action="consult", reply="Итого 17 500 ₽.", next_question="Добавить доставку?"),
            model_response(action="submit", scope="current"),
            model_response(action="consult", reply="Итого 22 000 ₽.", next_question="Привезти аппаратуру?",
                           offer_handoff=True),
        ]
        await self.respond(1, "А сколько будет стоить?")
        await self.respond(2, "Да")
        self.send.assert_not_awaited()
        state = Store().load(7)
        self.assertEqual(state.services, {"доставка": "да"})
        for i in range(dialog.MAX_HISTORY):
            dialog.remember(state, str(i), "Уточню.")
        Store().save(7, state)
        await self.respond(3, "Напомни итог")
        context = self.create.await_args.kwargs["messages"][0]["content"][1]["text"]
        self.assertIn('"доставка": "да"', context)
        self.assertEqual(self.answer.await_args.args[0], f"Итого 22 000 ₽.\n\n{handlers.OFFER_HANDOFF}")
        self.send.assert_not_awaited()

    async def test_direct_manager_request_can_skip_remaining_services(self):
        catalog = sheets.TariffCatalog("Бизнес", ("Бизнес",), {"доставка": "Доставка."})
        self.create.return_value = model_response(action="submit", scope="current", direct_request=True,
                                                  tariff="Бизнес")
        with patch.object(dialog, "get_tariffs", return_value=catalog):
            await self.respond(1, "Сразу передайте менеджеру заявку на Бизнес")
        self.assertEqual(self.answer.await_args.args[0], handlers.ASK_PHONE)

    async def test_declined_option_is_closed_when_model_omits_or_repeats_it(self):
        question = "Нужен звукорежиссёр?"
        acknowledgement = "Хорошо, без звукорежиссёра."
        self.create.side_effect = [
            model_response(
                action="consult", scope="current", tariff="Бизнес", option_question=question,
                reply="Комплект «Бизнес» стоит 16 000 ₽.",
            ),
            model_response(action="consult", reply=acknowledgement),
            model_response(action="consult", reply=acknowledgement, option_question=question),
        ]

        await self.respond(1, "Нужен комплект звука для корпоратива.")
        self.assertEqual(Store().load(7).option_question, question)

        await self.respond(2, "Не нужен")

        self.assertEqual(self.create.await_count, 3)
        self.assertEqual(self.answer.await_args.args[0], f"{acknowledgement}\n\n{handlers.OFFER_HANDOFF}")
        self.assertEqual(Store().load(7).option_question, "")
        self.send.assert_not_awaited()

    async def test_accepted_option_is_closed_when_model_repeats_it(self):
        question = "Нужна доставка и подключение? Привезём, подключим и заберём за 4 500 ₽."
        acknowledgement = "Добавила доставку в расчёт."
        self.create.side_effect = [
            model_response(action="consult", scope="current", tariff="Бизнес", reply="Комплект стоит 16 000 ₽.",
                           option_question=question),
            model_response(action="consult", scope="current", reply=acknowledgement, option_question=question,
                           details={"equipment": "С доставкой и подключением"}),
            model_response(action="consult", reply=acknowledgement),
        ]

        await self.respond(1, "Нужен комплект звука для корпоратива.")
        await self.respond(2, "Давайте")

        self.assertEqual(self.answer.await_args.args[0], f"{acknowledgement}\n\n{handlers.OFFER_HANDOFF}")
        state = Store().load(7)
        self.assertEqual(state.option_question, "")
        self.assertEqual(state.details["equipment"], "С доставкой и подключением")
        self.send.assert_not_awaited()

    async def test_start_excludes_old_dialogue_and_requests_from_new_session(self):
        store = Store()
        state = Conversation()
        old_lead = store.prepare(7, 90, state, {"event": "Старая свадьба", "phone": "+79990000000"})
        store.finish(7, old_lead, "sent", state)
        state.start_draft()
        state.history = [{"role": "assistant", "content": "Старый диалог"}]
        state.details["event"] = "Старый черновик"
        state.option_question = "Нужна старая доставка?"
        state.handoff_offered = True
        store.save(7, state)

        command = SimpleNamespace(
            from_user=SimpleNamespace(id=7), chat=SimpleNamespace(id=7), answer=self.answer,
        )
        await handlers.start(command)
        self.assertEqual(store.load(7), Conversation(
            history=[{"role": "assistant", "content": get_profile().welcome}],
        ))
        self.create.return_value = model_response(action="consult", reply="Какой формат мероприятия планируете?")
        await self.respond(91, "Подбираю звук на корпоратив")
        messages = self.create.await_args.kwargs["messages"]
        self.assertEqual(messages[1], {"role": "assistant", "content": get_profile().welcome})
        self.assertNotIn("Стар", str(messages))
        self.assertEqual([item.id for item in store.recent(7, None, None)], [old_lead.id])

    async def test_delivery_replaces_sound_engineer_question_then_continues_the_quote(self):
        engineer = "Нужен ли звукорежиссёр за 7 000 ₽?"
        delivery = "Нужна ли доставка с подключением и вывозом за 4 500 ₽?"
        quote = "С доставкой итоговая стоимость - 23 500 ₽ до 6 часов."
        location = "Площадка находится в городе?"
        self.create.side_effect = [
            model_response(
                action="consult", scope="current", tariff="Бизнес", option_question=engineer,
                details={"event": "Корпоратив", "guests": "45", "equipment": "4 микрофона, 5 часов"},
                reply="Два дополнительных микрофона - 3 000 ₽.\n\nИтого за оборудование 19 000 ₽.",
            ),
            model_response(
                action="consult", scope="current", option_question=delivery,
                details={"equipment": "4 микрофона, 5 часов, без звукорежиссёра"},
                reply="Итого за оборудование 19 000 ₽.",
            ),
            model_response(
                action="consult", scope="current", option_question="", next_question=location,
                details={"equipment": "4 микрофона, 5 часов, доставка, без звукорежиссёра"},
                reply=quote,
            ),
        ]

        await self.respond(1, "Корпоратив на 45 человек, на пять часов. Нужно четыре микрофона.")
        self.assertEqual(self.answer.await_args.args[0].split("\n\n"), [
            "Два дополнительных микрофона - 3 000 ₽.", "Итого за оборудование 19 000 ₽.", engineer,
        ])

        await self.respond(2, "Не нужен")
        self.assertEqual(self.answer.await_args.args[0], f"Итого за оборудование 19 000 ₽.\n\n{delivery}")

        await self.respond(3, "Да")
        self.assertEqual(self.answer.await_args.args[0], f"{quote}\n\n{location}")
        state = Store().load(7)
        self.assertEqual(state.details["event"], "Корпоратив")
        self.assertEqual(state.details["guests"], "45")
        self.assertEqual(state.option_question, "")
        self.send.assert_not_awaited()

    async def test_retry_cannot_reopen_an_old_request(self):
        store = Store()
        state = Conversation()
        legacy = store.prepare(7, 1, state, {"contact": "@anna", "notes": "Самовывоз"})
        store.finish(7, legacy, "failed", state)
        await self.respond(2, "повтори отправку №1")
        self.send.assert_not_awaited()
        self.create.assert_not_awaited()
        self.assertEqual(self.answer.await_args.args[0], handlers.CLARIFY_REFERENCE)

    async def test_opening_guest_count_does_not_depend_on_openrouter(self):
        state = Conversation(history=[{"role": "assistant", "content": get_profile().welcome}])
        Store().save(7, state)
        await self.respond(1, "Здравствуйте, 25")

        self.create.assert_not_awaited()
        self.answer.assert_awaited_once()
        self.assertIn("25", self.answer.await_args.args[0])
        self.assertIn("Какой формат мероприятия", self.answer.await_args.args[0])
        self.assertEqual(Store().load(7).details["guests"], "25")

    async def test_question_only_response_saves_guest_count_without_retry(self):
        question = "Какой формат мероприятия планируете?"
        self.create.return_value = model_response(
            action="consult", scope="current", reply=" ", next_question=question,
            details={"guests": "25"},
        )

        await self.respond(1, "На мероприятии будет 25 гостей")

        self.create.assert_awaited_once()
        self.answer.assert_awaited_once_with(question)
        self.assertEqual(Store().load(7).details["guests"], "25")

    async def test_option_question_only_response_is_shown_and_saved(self):
        question = "Нужна доставка?"
        self.create.return_value = model_response(
            action="consult", scope="current", option_question=question, option_service="доставка",
        )

        await self.respond(1, "Как получить аппаратуру?")

        self.create.assert_awaited_once()
        self.answer.assert_awaited_once_with(question)
        saved = Store().load(7)
        self.assertEqual(saved.option_question, question)
        self.assertEqual(saved.option_service, "доставка")

    async def test_handoff_only_response_shows_the_saved_quote(self):
        state = Conversation()
        state.start_draft()
        quote = "Комплект Бизнес - 6 000 ₽"
        state.details.update(tariff="Бизнес", quote=quote)
        Store().save(7, state)
        self.create.return_value = model_response(action="consult", scope="current", offer_handoff=True)

        await self.respond(1, "Комплект подходит")

        self.create.assert_awaited_once()
        self.answer.assert_awaited_once_with(f"{quote}\n\n{handlers.OFFER_HANDOFF}")
        self.assertTrue(Store().load(7).handoff_offered)
        self.send.assert_not_awaited()

    async def test_invalid_model_response_retries_without_losing_guest_count(self):
        first = model_response(action="consult", reply=" ", quote=[])
        first.id = "gen-first"
        reply = "Поняла, 25 человек. Какой формат мероприятия планируете?"
        self.create.side_effect = [
            first, model_response(action="consult", scope="current", details={"guests": "25"}, reply=reply),
        ]
        state = Conversation(history=[{"role": "assistant", "content": "Сколько гостей будет на свадьбе?"}])
        Store().save(7, state)
        with (
            patch.object(dialog.asyncio, "sleep", new_callable=AsyncMock),
            self.assertLogs(dialog.logger, level="WARNING") as logs,
        ):
            await self.respond(1, "Здравствуйте, 25")

        self.assertIn("reason=empty_reply generation_id=gen-first", logs.output[0])
        self.assertEqual(self.create.await_count, 2)
        original, retry = (call.kwargs["messages"] for call in self.create.await_args_list)
        self.assertEqual(retry[1:], original[1:])
        self.assertEqual(retry[0]["content"][:-1], original[0]["content"])
        self.assertIn("Ответь на последнее сообщение клиента заново", retry[0]["content"][-1]["text"])
        self.answer.assert_awaited_once_with(reply)
        self.send.assert_not_awaited()
        saved = Store().load(7)
        self.assertEqual(saved.details["guests"], "25")
        self.assertEqual(saved.history, [
            {"role": "assistant", "content": "Сколько гостей будет на свадьбе?"},
            {"role": "user", "content": "Здравствуйте, 25"},
            {"role": "assistant", "content": reply},
        ])

    async def test_provider_error_twice_leaves_history_and_logs_generation_id(self):
        first = SimpleNamespace(error={"message": "private provider detail"}, id="gen-first")
        second = model_response(action="submit")
        second.choices[0].error = {"message": "private provider detail"}
        second.id = "gen-second"
        self.create.side_effect = [first, second]
        state = Conversation(history=[{"role": "assistant", "content": "Сколько гостей будет на свадьбе?"}])
        Store().save(7, state)
        with (
            patch.object(dialog.asyncio, "sleep", new_callable=AsyncMock),
            self.assertLogs(handlers.logger, level="ERROR") as logs,
        ):
            await self.respond(1, "Здравствуйте, 25")

        self.assertIn("message_id=1 reason=provider_error generation_id=gen-second", logs.output[0])
        self.assertNotIn("private provider detail", logs.output[0])
        self.assertEqual(self.create.await_count, 2)
        self.answer.assert_awaited_once_with(handlers.REQUEST_FAILED)
        self.send.assert_not_awaited()
        self.assertEqual(Store().load(7), state)

    async def test_new_request_button_starts_a_clean_second_request(self):
        self.create.side_effect = [
            model_response(action="submit", scope="current", details={"guests": "70", "date": "25 декабря"}),
            model_response(action="consult", scope="current", details={"guests": "20", "date": "10 января"},
                           reply="Будут ли танцы?"),
            model_response(action="submit", scope="current", tariff="Бизнес"),
        ]
        await self.respond(1, "Передайте заявку. 25 декабря, 70 гостей. Телефон +79991234567")
        self.assertEqual(self.answer.await_args.args[0], "Заявка №1 передана менеджеру.")
        button = self.answer.await_args.kwargs["reply_markup"].inline_keyboard[0][0]
        self.assertEqual(button.text, "Новая заявка")

        await self.respond(2, "Ещё одно мероприятие")
        await self.respond(3, "Перенесите на пятницу")
        self.assertIn("Заявка №1 уже передана менеджеру.", self.answer.await_args.args[0])
        self.create.assert_awaited_once()
        self.send.assert_awaited_once()

        callback = SimpleNamespace(
            from_user=SimpleNamespace(id=7), data=button.callback_data, answer=AsyncMock(),
            message=SimpleNamespace(chat=SimpleNamespace(id=7), answer=self.answer),
        )
        await handlers.new_request(callback)
        callback.answer.assert_awaited_once_with()
        self.assertEqual(self.answer.await_args.args[0], get_profile().welcome)
        await self.respond(4, "Ещё одно мероприятие, 10 января, 20 гостей")
        messages = self.create.await_args.kwargs["messages"]
        self.assertNotIn("25 декабря", str(messages))
        self.assertNotIn("+79991234567", str(messages))
        await handlers.new_request(callback)
        self.assertEqual(Store().load(7).details["guests"], "20")

        await self.respond(5, "Берём Бизнес, телефон +79991234568")
        first, second = reversed(Store().recent(7, None, None))
        self.assertEqual((first.details["guests"], second.details["guests"]), ("70", "20"))
        self.assertIn("10 января", self.send.await_args_list[1].args[1])
        self.assertEqual(Store().load(7).submitted_id, second.id)
        await handlers.new_request(callback)
        self.assertEqual(Store().load(7).submitted_id, second.id)
        self.assertEqual(self.send.await_count, 2)

    async def test_wedding_tariffs_show_catalog_names_only_in_manager_notices(self):
        self.create.side_effect = [
            model_response(
                action="consult", scope="current", details={"event": "Свадьба"},
                reply="Для свадьбы подойдут «Комплект для танцев» и «Комплект для большого зала».",
                next_question="Какой вариант вам подходит?",
            ),
            model_response(
                action="submit", scope="current", tariff="корпоратив с танцами",
                tariff_display_name="Комплект для танцев",
            ),
        ]
        with patch.object(dialog, "get_tariffs", return_value=sheets.TariffCatalog(
            "Тариф: Корпоратив с танцами\nТариф: Большой корпоратив",
            ("Корпоратив с танцами", "Большой корпоратив"),
        )):
            await self.respond(1, "Подбираю звук на свадьбу")
            await self.respond(2, "Берём первый вариант. Телефон +79991234567")
            await self.respond(3, "В заявке №1 замените на комплект для большого зала")

        self.assertIn("Комплект для танцев", self.answer.await_args_list[0].args[0])
        for answer in self.answer.await_args_list:
            self.assertNotIn("корпоратив", answer.args[0].casefold())
        self.assertIn(
            "Комплект для танцев (Корпоратив с танцами)", self.send.await_args_list[0].args[1],
        )
        self.send.assert_awaited_once()

    async def test_known_failure_preserves_draft_and_retries_the_same_request(self):
        telegram_method = SendMessage(chat_id=-123, text="test")
        self.send.side_effect = [
            TelegramBadRequest(telegram_method, "Ошибка"), None,
        ]
        self.create.return_value = model_response(
            action="submit", scope="current", details={"guests": "70"}, tariff="Бизнес",
            tariff_display_name="Комплект <70>",
        )
        with self.assertLogs(handlers.logger, level="ERROR"):
            await self.respond(1, "Берём Бизнес на 70 гостей. Телефон +79991234567")
        self.assertIn("повтори отправку №1", self.answer.await_args.args[0])
        self.assertEqual(Store().load(7).details["guests"], "70")
        await self.respond(2, "повтори отправку №1")
        await self.respond(2, "повтори отправку №1")
        await self.respond(3, "повтори отправку №1")
        self.assertEqual(self.send.await_count, 2)
        for notice in self.send.await_args_list:
            self.assertIn("Комплект &lt;70&gt; (Бизнес)", notice.args[1])
        self.assertEqual(self.create.await_count, 1)
        deliveries = Store().recent(7, None, None)
        self.assertEqual([(item.id, item.status) for item in deliveries], [(1, "sent")])
        self.assertIsNone(Store().load(7).draft_id)

    async def test_uncertain_network_result_does_not_trigger_duplicate(self):
        self.send.side_effect = TelegramNetworkError(SendMessage(chat_id=-123, text="test"), "Timeout")
        self.create.return_value = model_response(action="submit", scope="current")
        with self.assertLogs(handlers.logger, level="WARNING"):
            await self.respond(1, "Хочу поговорить с менеджером. Телефон +79991234567")
        await self.respond(2, "повтори отправку №1")
        self.assertEqual(self.send.await_count, 1)
        self.assertIn("Не удалось подтвердить", self.answer.await_args.args[0])

    async def test_rate_limit_retries_before_ack_and_records_delivery_if_ack_fails(self):
        self.send.side_effect = [
            TelegramRetryAfter(SendMessage(chat_id=-123, text="test"), "Rate limit", 1),
            None,
        ]
        self.answer.side_effect = RuntimeError("Не удалось отправить ответ клиенту")
        self.create.return_value = model_response(action="submit", scope="current")
        with patch.object(handlers.asyncio, "sleep", new_callable=AsyncMock):
            with self.assertRaises(RuntimeError):
                await self.respond(1, "Хочу поговорить с менеджером. Телефон +79991234567")
        await self.respond(1, "Хочу поговорить с менеджером. Телефон +79991234567")
        self.assertEqual(self.send.await_count, 2)
        self.assertEqual(self.create.await_count, 1)
        self.assertEqual(Store().recent(7, None, None)[0].status, "sent")

    async def test_submitted_session_blocks_text_contact_voice_and_commands(self):
        self.create.return_value = model_response(action="submit", scope="current", tariff="Бизнес")
        await self.respond(1, "Выбираю Бизнес. Телефон +79991234567")
        await self.respond(2, "Да, подтверждаю Бизнес")
        await self.respond(3, "", contact=SimpleNamespace(user_id=7, phone_number="79991234567"))
        message = SimpleNamespace(from_user=SimpleNamespace(id=7), answer=self.answer)
        with patch.object(handlers.transcribe, "transcribe", new_callable=AsyncMock) as transcribe:
            await handlers.handle_voice(message)
            transcribe.assert_not_awaited()
        await handlers.start(message)
        await handlers.reset(message)
        await handlers.handle_unsupported(message)
        for answer in self.answer.await_args_list[1:]:
            self.assertIn("Заявка №1 уже передана менеджеру.", answer.args[0])
            self.assertEqual(answer.kwargs["reply_markup"].inline_keyboard[0][0].text, "Новая заявка")
        self.create.assert_awaited_once()
        self.send.assert_awaited_once()
        self.assertEqual(Store().load(7).submitted_id, 1)

    async def test_submitted_state_and_archived_request_survive_process_restart(self):
        self.create.return_value = model_response(action="submit", scope="current", details={"guests": "70"})
        await self.respond(1, "Передайте заявку на 70 гостей. Телефон +79991234567")
        result = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-c", """
from bot.profile import get_profile
from bot.storage import Store
store = Store()
state = store.load(7)
assert state.submitted_id == 1
assert not state.details and not state.history
assert store.recent(7, None, None)[0].status == "sent"
"""],
            capture_output=True, text=True, timeout=5,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        await self.respond(2, "Ещё одно мероприятие")
        self.assertIn("Заявка №1 уже передана менеджеру.", self.answer.await_args.args[0])
        self.create.assert_awaited_once()

    async def test_existing_sent_dialogue_gets_new_request_button_after_upgrade(self):
        store = Store()
        state = Conversation()
        lead = store.prepare(7, 1, state, {"event": "Свадьба"})
        store.finish(7, lead, "sent", state)
        legacy_state = {"history": [{"role": "assistant", "content": "Заявка передана менеджеру."}]}
        with store.connect() as db:
            db.execute("UPDATE conversations SET state = ? WHERE user_id = ?", (json.dumps(legacy_state), 7))

        await self.respond(2, "Хочу оформить ещё одну заявку")

        self.create.assert_not_awaited()
        self.assertIn(f"Заявка №{lead.id} уже передана менеджеру.", self.answer.await_args.args[0])
        self.assertEqual(self.answer.await_args.kwargs["reply_markup"].inline_keyboard[0][0].text, "Новая заявка")


class RoutingTests(StorageTestCase):
    async def test_refresh_prices_only_updates_from_the_leads_group(self):
        def group_command(chat_id, text="/refresh_prices"):
            return Update.model_validate({
                "update_id": 1,
                "message": {
                    "message_id": 1, "date": 0,
                    "chat": {"id": chat_id, "type": "supergroup"},
                    "text": text,
                },
            }).message

        bot = SimpleNamespace(me=AsyncMock(return_value=SimpleNamespace(username="SalesTestBot")))
        with (
            patch.object(sheets, "get_tariffs", side_effect=[Mock(), Timeout()]) as refresh,
            patch("aiogram.types.Message.reply", new_callable=AsyncMock) as reply,
        ):
            await handlers.router.message.trigger(group_command(-456), bot=bot)
            refresh.assert_not_awaited()
            reply.assert_not_awaited()

            await handlers.router.message.trigger(group_command(-123, "/refresh_prices@SalesTestBot"), bot=bot)
            refresh.assert_awaited_once_with(force_refresh=True)
            reply.assert_awaited_once_with("Прайс обновлён из Google Sheets.")

            await handlers.router.message.trigger(group_command(-123), bot=bot)
            reply.assert_awaited_with("Не удалось обновить прайс из Google Sheets. Попробуйте ещё раз позже.")

    async def test_typing_does_not_delay_replies(self):
        typing_started = asyncio.Event()
        typing_finished = asyncio.Event()

        async def send_chat_action(*_):
            typing_started.set()
            try:
                await asyncio.Future()
            finally:
                typing_finished.set()

        async def respond(*_):
            await typing_started.wait()
            self.assertFalse(typing_finished.is_set())

        message = SimpleNamespace(
            chat=SimpleNamespace(id=7), text="Вопрос",
            bot=SimpleNamespace(send_chat_action=send_chat_action),
        )
        with patch.object(handlers, "_respond", side_effect=respond) as reply:
            await asyncio.wait_for(handlers.handle_message(message), 1)
            reply.assert_awaited_once_with(message, "Вопрос")
        self.assertTrue(typing_finished.is_set())

    async def test_start_text_voice_and_reset_use_the_same_ordered_queue(self):
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        received = []
        sent = []
        callbacks = []

        def update(number, user_id=10, chat_type="private", **payload):
            return Update.model_validate({
                "update_id": number,
                "message": {
                    "message_id": number,
                    "date": 0,
                    "chat": {"id": user_id, "type": chat_type},
                    "from": {"id": user_id, "is_bot": False, "first_name": "Тест"},
                    **payload,
                },
            })

        async def telegram_call(_bot, method, **_):
            if isinstance(method, GetFile):
                return SimpleNamespace(file_path="voice.ogg")
            if isinstance(method, SendChatAction):
                return True
            if isinstance(method, SendMessage):
                sent.append((method.chat_id, method.text))
            if isinstance(method, AnswerCallbackQuery):
                callbacks.append(method.callback_query_id)

        async def chat(state, text):
            received.append(text)
            if text == "Первый":
                first_started.set()
                await release_first.wait()
            return dialog.Decision(action="consult", reply=f"Ответ: {text}. Какой формат планируете?"), None

        async def polling(dispatcher, bot):
            await dispatcher.feed_update(bot, update(1, text="/start"))
            first = asyncio.create_task(dispatcher.feed_update(bot, update(2, text="Первый")))
            await asyncio.wait_for(first_started.wait(), 1)
            voice = asyncio.create_task(dispatcher.feed_update(bot, update(
                3, voice={"duration": 1, "file_id": "voice", "file_unique_id": "unique"},
            )))
            reset = asyncio.create_task(dispatcher.feed_update(bot, update(4, text="/reset")))
            try:
                await asyncio.wait_for(dispatcher.feed_update(bot, update(5, 20, text="Другой")), 1)
                self.assertEqual(received, ["Первый", "Другой"])
            finally:
                release_first.set()
                await asyncio.gather(first, voice, reset)
            await dispatcher.feed_update(bot, update(6, -123, chat_type="group", text="Группа"))
            self.assertEqual(Store().load(10), Conversation())
            Store().save(10, Conversation(submitted_id=42))
            await dispatcher.feed_update(bot, Update.model_validate({
                "update_id": 7,
                "callback_query": {
                    "id": "new-request-button",
                    "from": {"id": 10, "is_bot": False, "first_name": "Тест"},
                    "chat_instance": "private-chat",
                    "data": "new_request:42",
                    "message": {"message_id": 42, "date": 1, "chat": {"id": 10, "type": "private"}},
                },
            }))
            self.assertEqual(Store().load(10), Conversation(
                history=[{"role": "assistant", "content": get_profile().welcome}],
            ))
            await bot.session.close()

        env = {
            "BOT_TOKEN": "123456:fake", "OPENROUTER_API_KEY": "fake", "GROQ_API_KEY": "fake",
            "GOOGLE_SHEETS_ID": "fake", "GROUP_ID": "-123",
        }
        with (
            patch.dict(os.environ, env),
            patch.object(main, "load_dotenv"),
            patch.object(sheets, "get_tariffs", return_value=sheets.TariffCatalog("Тест", ("Тест",))),
            patch.object(Dispatcher, "start_polling", polling),
            patch.object(Bot, "__call__", telegram_call),
            patch.object(Bot, "download_file", new_callable=AsyncMock, return_value=BytesIO(b"audio")),
            patch.object(handlers.transcribe, "transcribe", return_value="Голос"),
            patch.object(dialog, "chat", side_effect=chat),
        ):
            await main.main()

        private_answers = [text for chat_id, text in sent if chat_id == 10]
        self.assertEqual(private_answers[:3], [
            get_profile().welcome,
            "Ответ: Первый. Какой формат планируете?",
            "Ответ: Голос. Какой формат планируете?",
        ])
        self.assertTrue(private_answers[3].startswith("Диалог и черновик сброшены"))
        self.assertEqual(private_answers[4], get_profile().welcome)
        self.assertEqual(callbacks, ["new-request-button"])
        self.assertEqual(received, ["Первый", "Другой", "Голос"])
