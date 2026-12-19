import asyncio
import os
import threading
import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from aiogram import Bot, Dispatcher
from aiogram.exceptions import TelegramBadRequest, TelegramNetworkError
from aiogram.methods import GetFile, SendMessage
from aiogram.types import Update

from requests.exceptions import Timeout

import main
from bot import dialog, handlers, sheets


class DialogTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_one_terminal_action_for_a_known_tariff(self):
        catalog = sheets.TariffCatalog("Тариф: R&D <Plus>", ("R&D <Plus>",))
        cases = [
            ("Есть вариант. [[CONFIRMED:r&d <plus>]]", "R&D <Plus>", False),
            ("Свяжемся. [[TRANSFER]]", None, True),
            ("Уточним. [[CONFIRMED:Другой]]", None, False),
            ("Пример [[TRANSFER]] в середине.", None, False),
            ("Уточним. [[CONFIRMED:R&D <Plus>]] [[TRANSFER]]", None, False),
        ]
        for raw_reply, expected_tariff, expected_transfer in cases:
            with self.subTest(raw_reply=raw_reply):
                response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw_reply))])
                client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
                    create=AsyncMock(return_value=response),
                )))
                with (
                    patch.object(dialog, "get_tariffs", return_value=catalog),
                    patch.object(dialog, "_get_client", return_value=client),
                ):
                    reply, tariff, transfer = await dialog.chat(1, "Сообщение клиента")
                self.assertNotIn("[[", reply)
                self.assertEqual((tariff, transfer), (expected_tariff, expected_transfer))

    async def test_failed_model_call_preserves_context_and_requests_are_bounded(self):
        catalog = sheets.TariffCatalog("Тариф: Бизнес", ("Бизнес",))
        create = AsyncMock(side_effect=RuntimeError("Модель недоступна"))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        with (
            patch.dict(dialog._histories, clear=True),
            patch.object(dialog, "get_tariffs", return_value=catalog),
            patch.object(dialog, "_get_client", return_value=client),
        ):
            for _ in range(dialog.MAX_HISTORY):
                dialog.remember(1, "Сообщение", "Ответ")
            before = dialog._histories[1].copy()
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    await dialog.chat(1, "Вопрос")
            self.assertEqual(dialog._histories[1], before)
            messages = create.await_args.kwargs["messages"]
            self.assertLessEqual(len(messages), dialog.MAX_HISTORY + 1)
            self.assertEqual(messages[-1]["content"], "Вопрос")

    def test_telegram_html_escapes_text_and_keeps_supported_formatting(self):
        self.assertEqual(
            dialog._telegram_html("**R&D** <i>5 < 10 &amp; &notable <unknown>"),
            "<b>R&amp;D</b> <i>5 &lt; 10 &amp; &amp;notable &lt;unknown&gt;</i>",
        )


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

            clock.monotonic = lambda: 161.0
            worksheet.get_all_records = Mock(side_effect=OSError("Google Sheets недоступен"))
            with self.assertLogs(sheets.logger, level="WARNING"):
                self.assertIs(await sheets.get_tariffs(), first)
            self.assertIs(await sheets.get_tariffs(), first)
            worksheet.get_all_records.assert_called_once()
            client.open_by_key.assert_called_once_with("test")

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


class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_delivery_retries_before_ack_and_client_reply_failure_keeps_lead(self):
        message = SimpleNamespace(
            from_user=SimpleNamespace(id=7, full_name="Анна <R&D>", username=None),
            bot=SimpleNamespace(send_message=AsyncMock()),
            answer=AsyncMock(),
        )
        calls = []

        async def send(group_id, text):
            self.assertEqual(group_id, -123)
            self.assertIn("Анна &lt;R&amp;D&gt;", text)
            self.assertIn("R&amp;D &lt;Plus&gt;", text)
            calls.append("group")
            if len(calls) == 1:
                raise TelegramNetworkError(SendMessage(chat_id=group_id, text=text), "Недоступно")

        async def answer(text):
            self.assertEqual(text, "Заявка передана.")
            calls.append("client")
            raise TelegramBadRequest(SendMessage(chat_id=7, text=text), "Недоступно")

        message.bot.send_message.side_effect = send
        message.answer.side_effect = answer
        with (
            patch.dict(os.environ, GROUP_ID="-123"),
            patch.object(dialog, "chat", return_value=("Заявка передана.", "R&D <Plus>", False)),
            patch.object(dialog, "summarize", return_value="<b>Саммари</b>") as summarize,
            patch.object(handlers.asyncio, "sleep", new_callable=AsyncMock),
        ):
            with self.assertRaises(TelegramBadRequest):
                await handlers._respond(message, "Мой выбор")
        summarize.assert_awaited_once_with(7, "Мой выбор")
        self.assertEqual(calls, ["group", "group", "client"])

    async def test_permanent_failure_gives_honest_reply_and_escapes_summary_fallback(self):
        send = AsyncMock(side_effect=TelegramBadRequest(SendMessage(chat_id=-123, text="Заявка"), "Недоступно"))
        message = SimpleNamespace(
            from_user=SimpleNamespace(id=7, full_name="Анна", username=None),
            bot=SimpleNamespace(send_message=send),
            answer=AsyncMock(),
        )
        with (
            patch.dict(os.environ, GROUP_ID="-123"),
            patch.dict(dialog._histories, clear=True),
            patch.object(dialog, "chat", return_value=("Запрос передан.", None, True)),
            patch.object(dialog, "summarize", side_effect=RuntimeError),
            self.assertLogs(handlers.logger, level="ERROR"),
        ):
            await handlers._respond(message, "Контакт <Анна & Ко>")
            self.assertEqual(dialog._histories[7][-1]["content"], handlers.DELIVERY_FAILED)
        send.assert_awaited_once()
        self.assertIn("Контакт &lt;Анна &amp; Ко&gt;", send.await_args.args[1])
        message.answer.assert_awaited_once_with(handlers.DELIVERY_FAILED)


class RoutingTests(unittest.IsolatedAsyncioTestCase):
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
            if isinstance(method, SendMessage):
                sent.append((method.chat_id, method.text))

        async def chat(user_id, text):
            received.append((user_id, text))
            if text == "Первый":
                first_started.set()
                await release_first.wait()
            return f"Ответ: {text}", None, False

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
                self.assertEqual(received, [(10, "Первый"), (20, "Другой")])
            finally:
                release_first.set()
                await asyncio.gather(first, voice, reset)
            await dispatcher.feed_update(bot, update(6, -123, chat_type="group", text="Группа"))
            self.assertNotIn(10, dialog._histories)
            await bot.session.close()

        env = {
            "BOT_TOKEN": "123456:fake", "OPENROUTER_API_KEY": "fake", "GROQ_API_KEY": "fake",
            "GOOGLE_SHEETS_ID": "fake", "GROUP_ID": "-123",
        }
        with (
            patch.dict(os.environ, env),
            patch.dict(dialog._histories, clear=True),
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
        self.assertTrue(private_answers[3].startswith("Диалог сброшен"))
        self.assertEqual(received, [(10, "Первый"), (20, "Другой"), (10, "Голос")])
