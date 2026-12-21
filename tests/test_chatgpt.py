import asyncio
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

import httpx
from aiogram import Router
from openai import AsyncOpenAI

import main
from bot import chatgpt, dialog, sheets
from bot.storage import Conversation


class ChatGPTTests(unittest.IsolatedAsyncioTestCase):
    async def test_default_model_prefers_sol_over_astra_in_account_catalog(self):
        session = chatgpt.ChatGPTSession()
        catalog = {"models": [
            {"slug": "gpt-6.3-astra", "visibility": "list"},
            {"slug": "gpt-6.2-sol", "visibility": "list"},
        ]}
        with (
            patch.dict(os.environ, {"CHATGPT_MODEL": ""}),
            patch.object(session, "connect", return_value="oauth-token"),
            patch.object(chatgpt, "_request_json", return_value=catalog),
        ):
            self.assertEqual(await session.prepare(), "gpt-6.2-sol")
            catalog["models"].pop()
            with self.assertRaises(chatgpt.SessionError):
                await session.prepare()

    async def test_model_can_be_selected_in_environment(self):
        session = chatgpt.ChatGPTSession()
        with (
            patch.dict(os.environ, {"CHATGPT_MODEL": "gpt-6-luna"}),
            patch.object(session, "connect", return_value="oauth-token"),
            patch.object(session, "list_models") as list_models,
        ):
            self.assertEqual(await session.prepare(), "gpt-6-luna")
        list_models.assert_not_called()

    async def test_startup_in_chatgpt_mode_does_not_require_openrouter_key(self):
        env = {
            "LLM_PROVIDER": "chatgpt_subscription", "BOT_TOKEN": "123456:fake", "GROQ_API_KEY": "fake",
            "GOOGLE_SHEETS_ID": "fake", "GROUP_ID": "-123",
        }
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, {
                **env, "BOT_DB_PATH": str(Path(directory) / "test.sqlite3"),
            }, clear=True),
            patch.object(sheets, "get_tariffs", return_value=sheets.TariffCatalog("Тест", ("Тест",))),
            patch.object(main, "load_dotenv"),
            patch.object(main, "router", Router()),
            patch.object(chatgpt.local_session, "prepare", return_value="test-model") as prepare,
            patch.object(main.Dispatcher, "start_polling") as polling,
        ):
            await main.main()
        prepare.assert_awaited_once()
        polling.assert_awaited_once()

    async def test_chatgpt_stream_uses_existing_catalog_and_decision_validation(self):
        requests = []

        def respond(request):
            self.assertEqual(str(request.url), "https://api.openai.com/v1/responses")
            self.assertEqual(request.headers["Authorization"], "Bearer oauth-token")
            requests.append(json.loads(request.content))
            payload = {"action": "consult", "reply": "Поняла.", "scope": "current", "tariff": "бизнес"}
            if len(requests) > 1:
                payload["next_question"] = "Сколько гостей ожидаете?"
            event = {
                "type": "response.completed",
                "sequence_number": 1,
                "response": {
                    "id": "resp-test",
                    "output": [{"type": "message", "content": [{
                        "type": "output_text", "text": json.dumps(payload), "annotations": [],
                    }]}],
                },
            }
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"},
                text=f"event: response.completed\ndata: {json.dumps(event)}\n\n",
            )

        def client(**kwargs):
            return AsyncOpenAI(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))

        state = Conversation(history=[{"role": "assistant", "content": "Какое мероприятие планируете?"}])
        with (
            patch.dict(os.environ, {"LLM_PROVIDER": "chatgpt_subscription"}),
            patch.object(chatgpt.local_session, "model", "test-model"),
            patch.object(chatgpt.local_session, "access_token", return_value="oauth-token"),
            patch.object(dialog, "AsyncOpenAI", side_effect=client),
            patch.object(dialog, "_get_client", side_effect=AssertionError("Unexpected OpenRouter call")),
            patch.object(dialog, "get_tariffs", return_value=sheets.TariffCatalog("Тариф: Бизнес", ("Бизнес",))),
        ):
            decision, tariff = await dialog.chat(state, "Корпоратив")

        self.assertEqual(decision.next_question, "Сколько гостей ожидаете?")
        self.assertEqual(tariff, "Бизнес")
        self.assertEqual(len(requests), 2)
        first, second = requests
        self.assertEqual(first["input"], [*state.history, {"role": "user", "content": "Корпоратив"}])
        self.assertIn("Тариф: Бизнес", first["instructions"])
        self.assertIn("Первая версия ответа", second["instructions"])
        self.assertTrue(first["stream"])
        self.assertFalse(first["store"])
        self.assertEqual(first["model"], "test-model")
        self.assertTrue(first["text"]["format"]["strict"])
        schema = first["text"]["format"]["schema"]
        for node in [schema, *schema["$defs"].values()]:
            self.assertEqual(set(node["properties"]), set(node["required"]))

    async def test_sign_in_and_concurrent_token_refresh_keep_one_private_session(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / ".chatgpt-session.json"
            session = chatgpt.ChatGPTSession(path)
            issued = {
                "id_token": "test-id-token", "access_token": "first", "refresh_token": "refresh-first",
                "expires_in": 1, "scope": chatgpt.PLAN_SCOPE,
            }
            refreshed = {"access_token": "second", "refresh_token": "refresh-second", "expires_in": 3600}
            with (
                patch.object(chatgpt, "_authorize", return_value=("oaiapp_test", "code", "uri", "proof", "nonce")),
                patch.object(chatgpt, "_verify_identity", return_value="subject"),
                patch.object(chatgpt, "_request_json", new=AsyncMock(side_effect=[issued, refreshed])) as request,
            ):
                self.assertEqual(await session.sign_in(), "first")
                restarted = chatgpt.ChatGPTSession(path)
                self.assertEqual(await asyncio.gather(restarted.access_token(), restarted.access_token()),
                                 ["second", "second"])

            self.assertEqual(request.await_count, 2)
            self.assertEqual(request.await_args.kwargs["form"]["refresh_token"], "refresh-first")
            saved = json.loads(path.read_text())
            self.assertEqual(saved["refresh_token"], "refresh-second")
            self.assertEqual(saved["scope"], chatgpt.PLAN_SCOPE)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
