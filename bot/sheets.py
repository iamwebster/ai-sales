import asyncio
import csv
import logging
import os
import re
import time
from dataclasses import dataclass, field

import gspread
from google.auth.exceptions import TransportError
from google.oauth2.service_account import Credentials
from requests.exceptions import ConnectionError, Timeout

from bot.profile import ROOT, get_profile

logger = logging.getLogger(__name__)

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets.readonly",
    "https://www.googleapis.com/auth/drive.readonly",
]


@dataclass(frozen=True)
class TariffCatalog:
    description: str
    names: tuple[str, ...]
    services: dict[str, str] = field(default_factory=dict)


_cache: TariffCatalog | None = None
_refresh_at = 0.0
_refresh_lock = asyncio.Lock()
_gspread_client: gspread.Client | None = None
_spreadsheet: gspread.Spreadsheet | None = None
CACHE_TTL = 60 * 60  # 1 час
RETRY_DELAY = 5
NAME_HEADERS = ("тариф", "название тарифа", "позиция", "название", "tariff", "plan", "name")


def _get_client() -> gspread.Client:
    global _gspread_client
    if _gspread_client is None:
        creds = Credentials.from_service_account_file(str(ROOT / "google_credentials.json"), scopes=SCOPES)
        _gspread_client = gspread.authorize(creds)
        _gspread_client.set_timeout((5, 10))
    return _gspread_client


def service_name(text: str) -> str:
    if not get_profile().sound_rental:
        return ""
    text = text.casefold().replace("ё", "е")
    if re.search(r"достав|привез|привоз|самовывоз", text):
        return "доставка"
    if re.search(r"звукорежисс|специалист по звуку|звукооператор", text):
        return "звукорежиссёр"
    if "стойк" in text:
        return "микрофон на стойке"
    if "микрофон" in text:
        return "дополнительный микрофон"
    return ""


class CatalogError(RuntimeError):
    pass


def price_file() -> str:
    return os.getenv("BOT_PRICE_FILE", "").strip()


def _read_rows() -> list[dict]:
    global _spreadsheet
    spreadsheet_id = os.getenv("GOOGLE_SHEETS_ID", "").strip()
    if bool(price_file()) == bool(spreadsheet_id):
        raise CatalogError("Задайте ровно один источник прайса: BOT_PRICE_FILE или GOOGLE_SHEETS_ID.")
    if price_file():
        path = get_profile().directory / price_file()
        try:
            with path.open(encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file, strict=True)
                keys = [key.strip().casefold() for key in reader.fieldnames or []]
                if len(keys) < 2 or "" in keys or len(set(keys)) != len(keys):
                    raise CatalogError(f"{path}: нужны уникальные заголовки и разделитель запятая.")
                rows = list(reader)
                if any(None in row or None in row.values() for row in rows):
                    raise CatalogError(f"{path}: проверьте число колонок и кавычки в CSV.")
                return rows
        except (csv.Error, OSError, UnicodeError) as error:
            raise CatalogError(f"Не удалось прочитать CSV {path}. Проверьте путь, формат и UTF-8.") from error
    if _spreadsheet is None or _spreadsheet.id != spreadsheet_id:
        _spreadsheet = _get_client().open_by_key(spreadsheet_id)
    return _spreadsheet.sheet1.get_all_records(numericise_ignore=["all"])


def _read_tariffs() -> TariffCatalog:
    sound_rental = get_profile().sound_rental
    rows = _read_rows()
    if not rows or not rows[0]:
        raise CatalogError("Прайс пуст. Добавьте заголовки и хотя бы одну основную позицию.")

    headers = {str(key).strip().casefold(): key for key in rows[0]}
    name_key = next((headers[key] for key in NAME_HEADERS if key in headers), next(iter(rows[0])))
    if str(name_key).strip().casefold() in {"категория", "цена", "цена, ₽", "единица", "условия"}:
        raise CatalogError("Добавьте колонку «Позиция» с названием товара или услуги.")
    lines = []
    names = []
    services = {}
    for row in rows:
        name_value = row[name_key]
        name = str(name_value).strip() if name_value is not None else ""
        if not name:
            continue
        category = str(row.get(headers.get("категория"), "")).strip().casefold()
        if category == "доплата":
            # Overtime is a pricing condition. Both delivery zones share one choice.
            if not sound_rental or not re.search(r"дополнительный час|дольше .*час", name, re.I):
                key = service_name(name) or name
                price = row.get(headers.get("цена, ₽"))
                unit = row.get(headers.get("единица"))
                cost = f" - {price} ₽" if price is not None and price != "" else ""
                if cost and unit:
                    cost += f" ({unit})"
                conditions = row.get(headers.get("условия"))
                if not cost:
                    cost = " - " + (conditions or "стоимость уточнит менеджер")
                elif conditions:
                    cost += f". {conditions}"
                services[key] = services.get(key, "") + f"{name}{cost.rstrip('.')}. "
        else:
            names.append(name)
        parts = [f"{key}: {value}" for key, value in row.items() if value is not None and value != ""]
        lines.append(" | ".join(parts))
    if not names:
        raise CatalogError("В прайсе нет основных позиций. Проверьте колонку «Позиция» и категории.")
    description = "\n".join(lines)
    return TariffCatalog(description, tuple(names), services)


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
                logger.warning("Ошибка чтения прайса: type=%s status=%s retry=%s",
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
