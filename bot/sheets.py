import asyncio
import logging
import os
import time
from dataclasses import dataclass

import gspread
from google.auth.exceptions import TransportError
from google.oauth2.service_account import Credentials
from requests.exceptions import ConnectionError, Timeout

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
_spreadsheet: gspread.Spreadsheet | None = None
CACHE_TTL = 60 * 60  # 1 час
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
    global _spreadsheet
    spreadsheet_id = os.environ["GOOGLE_SHEETS_ID"]
    if _spreadsheet is None or _spreadsheet.id != spreadsheet_id:
        _spreadsheet = _get_client().open_by_key(spreadsheet_id)
    sheet = _spreadsheet.sheet1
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


async def get_tariffs(*, force_refresh: bool = False) -> TariffCatalog:
    global _cache, _refresh_at
    if not force_refresh and _cache is not None and _refresh_lock.locked():
        return _cache

    async with _refresh_lock:
        if not force_refresh and time.monotonic() < _refresh_at:
            if _cache is None:
                raise RuntimeError("Каталог тарифов временно недоступен")
            return _cache

        for attempt in range(2):
            try:
                _cache = await asyncio.to_thread(_read_tariffs)
            except Exception as error:
                status = error.code if isinstance(error, gspread.exceptions.APIError) else None
                transient = isinstance(error, (ConnectionError, Timeout, TransportError)) or (
                    isinstance(status, int) and (status in {408, 429} or 500 <= status < 600)
                )
                retry = _cache is None and attempt == 0 and transient
                logger.warning("Ошибка чтения Google Sheets: type=%s status=%s retry=%s",
                               type(error).__name__, status, retry)
                if retry:
                    await asyncio.sleep(0.5)
                    continue
                _refresh_at = time.monotonic() + RETRY_DELAY
                if _cache is None or force_refresh:
                    raise
            else:
                _refresh_at = time.monotonic() + CACHE_TTL
            return _cache
