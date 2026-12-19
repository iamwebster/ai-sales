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
from aiogram.methods import GetFile, SendChatAction, SendMessage
from aiogram.types import Update
from openai import AsyncOpenAI
from requests.exceptions import Timeout

import main
from bot import dialog, handlers, sheets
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
                decision, _ = await dialog.chat(Conversation(), "Здравствуйте, 25", [])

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
            decision, tariff = await dialog.chat(Conversation(), "Выбираю тариф", [])
            self.assertEqual(decision.action, "submit")
            self.assertEqual(tariff, "R&D <Plus>")
            _, unknown = await dialog.chat(Conversation(), "Другой", [])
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
                await dialog.chat(state, "Вопрос", [])

        self.assertEqual(len(state.history), 40)
        self.assertEqual(state.history, before)
        messages = create.await_args.kwargs["messages"]
        schema = create.await_args.kwargs["response_format"]["json_schema"]["schema"]
        self.assertIn("reply", schema["required"])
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
        self.assertTrue(self.answer.await_args.kwargs["reply_markup"].remove_keyboard)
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

    async def test_retry_of_legacy_delivery_waits_for_phone_and_keeps_reference(self):
        store = Store()
        state = Conversation()
        legacy = store.prepare(7, 1, state, {"contact": "@anna", "notes": "Самовывоз"})
        store.finish(7, legacy, "failed", state)
        await self.respond(2, "повтори отправку №1")
        self.send.assert_not_awaited()
        self.assertEqual(self.answer.await_args.args[0], handlers.ASK_PHONE)
        await self.respond(3, "8 (999) 123-45-67")
        self.send.assert_awaited_once()
        self.assertIn("<b>Телефон:</b> 89991234567", self.send.await_args.args[1])
        self.assertEqual([(item.id, item.status) for item in store.recent(7, None, None)], [(1, "sent")])

    async def test_opening_guest_count_does_not_depend_on_openrouter(self):
        state = Conversation(history=[{"role": "assistant", "content": handlers.WELCOME_MESSAGE}])
        Store().save(7, state)
        await self.respond(1, "Здравствуйте, 25")

        self.create.assert_not_awaited()
        self.answer.assert_awaited_once()
        self.assertIn("25", self.answer.await_args.args[0])
        self.assertIn("Какой формат мероприятия", self.answer.await_args.args[0])
        self.assertEqual(Store().load(7).details["guests"], "25")

    async def test_invalid_model_response_retries_without_losing_guest_count(self):
        first = model_response(action="consult", reply=" ")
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
        self.assertEqual(self.create.await_args_list[0], self.create.await_args_list[1])
        self.answer.assert_awaited_once_with(reply)
        self.send.assert_not_awaited()
        saved = Store().load(7)
        self.assertEqual(saved.details["guests"], "25")
        self.assertEqual(saved.history, [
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

    async def test_second_event_is_separate_and_changes_only_notify_manager(self):
        self.create.side_effect = [
            model_response(
                action="consult", scope="current", details={"date": "25 декабря", "guests": "70"},
                reply="Нужен ли микрофон?",
            ),
            model_response(action="submit", scope="current", details={"contact": "<Анна & Ко>"}),
            model_response(
                action="consult", scope="new", details={"date": "10 января", "guests": "20"},
                reply="Для второго мероприятия подберём отдельный комплект.",
            ),
            model_response(action="submit", scope="current", tariff="Бизнес"),
            model_response(action="consult", reply="По какой из двух заявок нужно передать изменение?"),
            model_response(action="update", reference=1, change="Будет 90 гостей"),
            model_response(action="status", reference=1),
        ]
        await self.respond(1, "25 декабря, 70 гостей")
        self.assertEqual(Store().load(7).details["guests"], "70")
        await self.respond(2, "Свяжите с менеджером, контакт <Анна & Ко>, мой номер +79991234567")
        await self.respond(3, "Ещё одно мероприятие, 10 января, 20 гостей")
        self.assertNotIn("contact", Store().load(7).details)
        await self.respond(4, "Берём Бизнес, телефон +79991234568")
        first, second = reversed(Store().recent(7, None, None))
        self.assertEqual((first.details["guests"], second.details["guests"]), ("70", "20"))
        first_notice = self.send.await_args_list[0].args[1]
        second_notice = self.send.await_args_list[1].args[1]
        self.assertIn("&lt;Анна &amp; Ко&gt;", first_notice)
        self.assertIn("10 января", second_notice)
        self.assertNotIn("25 декабря", second_notice)

        await self.respond(5, "Перенесите на пятницу")
        self.assertIn("По какой", self.answer.await_args.args[0])
        await self.respond(6, "В заявке №1 будет 90 гостей")
        self.assertIn("Уточнение к заявке №1", self.send.await_args.args[1])
        self.assertIn("90 гостей", self.send.await_args.args[1])
        self.assertEqual(Store().recent(7, None, None)[-1].details["guests"], "70")
        await self.respond(7, "Заявка №1 уже передана?")
        self.assertEqual(self.answer.await_args.args[0], "Заявка №1 передана менеджеру.")
        self.assertEqual(self.send.await_count, 3)

    async def test_wedding_tariffs_show_catalog_names_only_in_manager_notices(self):
        self.create.side_effect = [
            model_response(
                action="consult", scope="current", details={"event": "Свадьба"},
                reply="Для свадьбы подойдут «Комплект для танцев» и «Комплект для большого зала».",
            ),
            model_response(
                action="submit", scope="current", tariff="корпоратив с танцами",
                tariff_display_name="Комплект для танцев",
            ),
            model_response(
                action="update", reference=1, change="Клиент просит заменить комплект",
                tariff="Большой корпоратив", tariff_display_name="Комплект для большого зала",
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
        self.assertIn(
            "Комплект для большого зала (Большой корпоратив)", self.send.await_args_list[1].args[1],
        )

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

    async def test_repeat_confirmation_and_another_users_reference_do_not_send(self):
        self.create.side_effect = [
            model_response(action="submit", scope="current", tariff="Бизнес"),
            model_response(action="submit", scope="current", tariff="Бизнес"),
            model_response(action="update", reference=1, change="Отмена"),
        ]
        await self.respond(1, "Выбираю Бизнес. Телефон +79991234567")
        await self.respond(2, "Да, подтверждаю Бизнес")
        await self.respond(1, "Отмените заявку №1", user_id=8)
        self.assertEqual(self.send.await_count, 1)
        self.assertEqual(self.answer.await_args.args[0], handlers.CLARIFY_REFERENCE)

    async def test_draft_and_sent_lead_survive_process_restart_and_reset_keeps_lead(self):
        self.create.side_effect = [
            model_response(action="submit", scope="current", details={"guests": "70"}),
            model_response(action="consult", scope="new", details={"date": "15 февраля"}, reply="Сколько гостей?"),
        ]
        await self.respond(1, "Передайте заявку на 70 гостей. Телефон +79991234567")
        await self.respond(2, "Ещё одно мероприятие 15 февраля")
        result = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-c", """
from bot.storage import Store
store = Store()
assert store.load(7).details == {"date": "15 февраля"}
assert store.recent(7, None, None)[0].status == "sent"
"""],
            capture_output=True, text=True, timeout=5,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        await handlers.reset(SimpleNamespace(from_user=SimpleNamespace(id=7), answer=self.answer))
        self.assertEqual(Store().load(7), Conversation())
        self.assertEqual(Store().recent(7, None, None)[0].details, {"guests": "70", "phone": "+79991234567"})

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

        async def chat(state, text, deliveries):
            received.append(text)
            if text == "Первый":
                first_started.set()
                await release_first.wait()
            return dialog.Decision(action="consult", reply=f"Ответ: {text}"), None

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
            await bot.session.close()

        env = {
            "BOT_TOKEN": "123456:fake", "OPENROUTER_API_KEY": "fake", "GROQ_API_KEY": "fake",
            "GOOGLE_SHEETS_ID": "fake", "GROUP_ID": "-123",
        }
        with (
            patch.dict(os.environ, env),
            patch.object(main, "load_dotenv"),
            patch.object(Dispatcher, "start_polling", polling),
            patch.object(Bot, "__call__", telegram_call),
            patch.object(Bot, "download_file", new_callable=AsyncMock, return_value=BytesIO(b"audio")),
            patch.object(handlers.transcribe, "transcribe", return_value="Голос"),
            patch.object(dialog, "chat", side_effect=chat),
        ):
            await main.main()

        private_answers = [text for chat_id, text in sent if chat_id == 10]
        self.assertEqual(private_answers[:3], [handlers.WELCOME_MESSAGE, "Ответ: Первый", "Ответ: Голос"])
        self.assertTrue(private_answers[3].startswith("Диалог и черновик сброшены"))
        self.assertEqual(received, ["Первый", "Другой", "Голос"])
