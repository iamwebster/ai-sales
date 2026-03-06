import os
import time
import gspread
from google.oauth2.service_account import Credentials

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets.readonly",
    "https://www.googleapis.com/auth/drive.readonly",
]

_cache: dict = {"data": None, "ts": 0}
CACHE_TTL = 300  # 5 минут


def _get_client() -> gspread.Client:
    creds = Credentials.from_service_account_file("google_credentials.json", scopes=SCOPES)
    return gspread.authorize(creds)


def get_tariffs() -> str:
    now = time.time()
    if _cache["data"] and now - _cache["ts"] < CACHE_TTL:
        return _cache["data"]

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
