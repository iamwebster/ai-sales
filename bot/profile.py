import os
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOUND_RENTAL = ROOT / "profiles" / "sound-rental"


@dataclass(frozen=True)
class SalesProfile:
    directory: Path
    labels: dict[str, str]
    prompt: str
    welcome: str
    sound_rental: bool


def _read_text(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError) as error:
        raise RuntimeError(f"Не удалось прочитать {path}. Проверьте, что файл доступен и сохранён в UTF-8.") from error
    if not text:
        raise RuntimeError(f"Файл {path} пуст.")
    return text


@lru_cache(maxsize=1)
def _load_profile(configured_path: str) -> SalesProfile:
    directory = (ROOT / configured_path).resolve() if configured_path else SOUND_RENTAL
    prompt = _read_text(directory / "prompt.md")
    welcome_path = directory / "welcome.txt"
    welcome = _read_text(welcome_path)
    if len(welcome) > 4096:
        raise RuntimeError(f"Приветствие в {welcome_path} должно содержать не больше 4096 символов.")
    common = _read_text(ROOT / "bot" / "system_prompt.md")
    settings_path = directory / "profile.toml"
    try:
        settings = tomllib.loads(_read_text(settings_path)) if settings_path.exists() else {}
    except tomllib.TOMLDecodeError as error:
        raise RuntimeError(f"Ошибка в {settings_path}: {error}") from error
    sound = settings.pop("sound_rental", False)
    labels = settings.pop("labels", {})
    if settings or not isinstance(sound, bool) or not isinstance(labels, dict):
        raise RuntimeError(f"Проверьте sound_rental и [labels] в {settings_path}")
    allowed = {"event", "venue", "guests", "equipment", "date", "budget", "notes", "contact", "tariff"}
    if not labels.keys() <= allowed or any(
        not isinstance(value, str) or not 1 <= len(value.strip()) <= 60 for value in labels.values()
    ):
        raise RuntimeError(f"Проверьте названия полей [labels] в {settings_path}")
    if not sound:
        labels = {
            "event": "Задача", "venue": "Место", "guests": "Количество",
            "equipment": "Состав заказа", "tariff": "Выбранная позиция", **labels,
        }
    prompt = f"{common}\n\nНАСТРОЙКИ БИЗНЕСА\n\n{prompt}"
    if labels:
        prompt += "\n\nЗначение полей заявки для этого бизнеса:\n" + "\n".join(
            f"{key}: {label}" for key, label in labels.items()
        )
    return SalesProfile(directory, labels, prompt, welcome, sound)


def get_profile() -> SalesProfile:
    return _load_profile(os.environ.get("BOT_PROFILE_DIR", "").strip())
