import asyncio
import logging
import os
import time
from dataclasses import dataclass

import gspread
from google.oauth2.service_account import Credentials

logger = logging.getLogger(__name__)

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets.readonly",
    "https://www.googleapis.com/auth/drive.readonly",
]


@dataclass(frozen=True)
class TariffCatalog:
    description: str
    names: tuple[str, ...]


_cache: TariffCatalog | None = None
_refresh_at = 0.0
_refresh_lock = asyncio.Lock()
_gspread_client: gspread.Client | None = None
CACHE_TTL = 60  # 1 минута
RETRY_DELAY = 5
NAME_HEADERS = ("тариф", "название тарифа", "название", "tariff", "plan", "name")


def _get_client() -> gspread.Client:
    global _gspread_client
    if _gspread_client is None:
        creds = Credentials.from_service_account_file("google_credentials.json", scopes=SCOPES)
        _gspread_client = gspread.authorize(creds)
        _gspread_client.set_timeout((5, 10))
    return _gspread_client


def _read_tariffs() -> TariffCatalog:
    sheet = _get_client().open_by_key(os.environ["GOOGLE_SHEETS_ID"]).sheet1
    rows = sheet.get_all_records(numericise_ignore=["all"])
    if not rows:
        return TariffCatalog("В каталоге сейчас нет доступных тарифов.", ())

    headers = {str(key).strip().casefold(): key for key in rows[0]}
    name_key = next((headers[key] for key in NAME_HEADERS if key in headers), next(iter(rows[0])))
    lines = []
    names = []
    for row in rows:
        name_value = row[name_key]
        name = str(name_value).strip() if name_value is not None else ""
        if not name:
            continue
        names.append(name)
        parts = [f"{key}: {value}" for key, value in row.items() if value is not None and value != ""]
        lines.append(" | ".join(parts))
    description = "\n".join(lines) or "В каталоге сейчас нет доступных тарифов."
    return TariffCatalog(description, tuple(names))


async def get_tariffs() -> TariffCatalog:
    global _cache, _refresh_at
    if _cache is not None and _refresh_lock.locked():
        return _cache

    async with _refresh_lock:
        if time.monotonic() < _refresh_at:
            if _cache is None:
                raise RuntimeError("Каталог тарифов временно недоступен")
            return _cache

        try:
            _cache = await asyncio.to_thread(_read_tariffs)
        except Exception as error:
            logger.warning("Ошибка чтения тарифов из Google Sheets: %s", type(error).__name__)
            _refresh_at = time.monotonic() + RETRY_DELAY
            if _cache is None:
                raise
        else:
            _refresh_at = time.monotonic() + CACHE_TTL
        return _cache
