from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.json"


@dataclass(frozen=True)
class AppConfig:
    orders_url: str | None = None
    credits_url: str | None = None


def load_app_config(config_path: str | Path | None = None) -> AppConfig:
    resolved_path = Path(config_path).expanduser().resolve() if config_path else DEFAULT_CONFIG_PATH
    file_config = _load_json_config(resolved_path)

    orders_url = _normalize_setting(os.getenv("ORDERS_URL")) or file_config.get("orders_url")
    credits_url = _normalize_setting(os.getenv("CREDITS_URL")) or file_config.get("credits_url")

    return AppConfig(
        orders_url=orders_url,
        credits_url=credits_url,
    )


def _load_json_config(config_path: Path) -> dict[str, str | None]:
    if not config_path.exists():
        return {"orders_url": None, "credits_url": None}

    try:
        with config_path.open("r", encoding="utf-8") as config_file:
            loaded = json.load(config_file)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in config file: {config_path}") from exc

    if not isinstance(loaded, dict):
        raise ValueError(f"Config file must contain a JSON object: {config_path}")

    return {
        "orders_url": _normalize_setting(loaded.get("orders_url")),
        "credits_url": _normalize_setting(loaded.get("credits_url")),
    }


def _normalize_setting(value: object) -> str | None:
    if value is None:
        return None

    text = str(value).strip()
    return text or None
