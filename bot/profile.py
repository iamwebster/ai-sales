import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOUND_RENTAL = ROOT / "profiles" / "sound-rental"


@dataclass(frozen=True)
class SalesProfile:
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
    return SalesProfile(f"{common}\n\nНАСТРОЙКИ БИЗНЕСА\n\n{prompt}", welcome, directory == SOUND_RENTAL)


def get_profile() -> SalesProfile:
    return _load_profile(os.environ.get("BOT_PROFILE_DIR", "").strip())
