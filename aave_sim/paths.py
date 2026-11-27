"""Пути к локальным данным и настройкам проекта."""

from pathlib import Path

ROOT           = Path(__file__).resolve().parents[1]
DATA           = ROOT / "data"
ENV_FILE       = ROOT / ".env"
RAW            = DATA / "raw"
LEGACY_INTERIM = DATA / "interim" / "legacy"
LEGACY_DECODED = LEGACY_INTERIM / "decoded" / "v3_core"
