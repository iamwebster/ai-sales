import logging
import os
import time
import gspread
from google.oauth2.service_account import Credentials

logger = logging.getLogger(__name__)

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets.readonly",
    "https://www.googleapis.com/auth/drive.readonly",
]

_cache: dict = {"data": None, "ts": 0}
_gspread_client: gspread.Client | None = None
CACHE_TTL = 60  # 1 минута


def _get_client() -> gspread.Client:
    global _gspread_client
    if _gspread_client is None:
        creds = Credentials.from_service_account_file("google_credentials.json", scopes=SCOPES)
        _gspread_client = gspread.authorize(creds)
    return _gspread_client


def get_tariffs() -> str:
    now = time.time()
    if _cache["data"] and now - _cache["ts"] < CACHE_TTL:
        return _cache["data"]

    try:
        client = _get_client()
        sheet = client.open_by_key(os.environ["GOOGLE_SHEETS_ID"]).sheet1
        rows = sheet.get_all_records()

        lines = []
        for row in rows:
            parts = [f"{k}: {v}" for k, v in row.items() if v]
            lines.append(" | ".join(parts))

        result = "\n".join(lines)
        _cache["data"] = result
        _cache["ts"] = now
        return result
    except Exception as e:
        logger.error("Ошибка чтения тарифов из Google Sheets: %s", e)
        if _cache["data"]:
            logger.warning("Возвращаем устаревший кэш тарифов")
            return _cache["data"]
        raise
