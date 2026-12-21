import os
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import main
from bot import sheets
from bot.profile import ROOT, get_profile


class SetupTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {
            "BOT_TOKEN": "123456:fake", "GROUP_ID": "-123", "OPENROUTER_API_KEY": "fake",
            "BOT_PROFILE_DIR": "profiles/template", "BOT_PRICE_FILE": "prices.csv",
            "BOT_DB_PATH": str(self.directory / "test.sqlite3"),
        }, clear=True))
        self.enterContext(patch.object(main, "load_dotenv"))
        self.enterContext(patch.object(sheets, "_cache", None))
        self.enterContext(patch.object(sheets, "_refresh_at", 0))

    async def test_check_without_google_or_voice(self):
        with patch.object(main.Dispatcher, "start_polling") as polling:
            await main.main(check=True)
        polling.assert_not_called()
        self.assertTrue((self.directory / "test.sqlite3").is_file())
        self.assertEqual(sheets._cache.names, ("Консультация",))

    def test_copied_sound_profile_retains_behavior(self):
        path = shutil.copytree(ROOT / "profiles/sound-rental", self.directory / "copy")
        os.environ["BOT_PROFILE_DIR"] = str(path)
        self.assertTrue(get_profile().sound_rental)
        self.assertIn("доставка", sheets._read_tariffs().services)

    def test_invalid_catalogs_fail_before_polling(self):
        path = self.directory / "prices.csv"
        os.environ["BOT_PRICE_FILE"] = str(path)
        for data in ("", "Позиция;Цена\nТест;5", "Позиция,Цена\nТест,1,2",
                     "Категория,Позиция\nДоплата,Тест"):
            with self.subTest(data=data), self.assertRaises(sheets.CatalogError):
                path.write_text(data, encoding="utf-8")
                sheets._read_tariffs()
        os.environ["GOOGLE_SHEETS_ID"] = "another"
        with self.assertRaisesRegex(sheets.CatalogError, "один источник"):
            sheets._read_tariffs()

    async def test_group_lookup_only_prints_requested_group(self):
        from types import SimpleNamespace

        def update(chat_type, text):
            chat = SimpleNamespace(id=-123, type=chat_type, title="Отдел продаж")
            return SimpleNamespace(message=SimpleNamespace(chat=chat, text=text))

        with (
            patch.object(main.Bot, "get_updates", return_value=[
                update("private", "/group_id"), update("group", "текст"),
                update("supergroup", "/group_id@Bot"),
            ]),
            patch("builtins.print") as output,
        ):
            await main.show_groups()
        output.assert_called_once_with("Отдел продаж  GROUP_ID=-123")
