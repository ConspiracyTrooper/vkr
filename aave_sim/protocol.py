"""Единый протокол эксперимента: временные границы выборок, стресс-эпизоды и исключения."""

import hashlib
import json
import re
from datetime import date
from pathlib import Path

from .paths import DATA, ROOT

PROTOCOL_VERSION = "1.0"
ADDRESS_RE       = re.compile(r"^0x[0-9a-f]{40}$")

# Границы выборок привязаны к первому блоку >= 00:00:00 UTC выбранных дат,
# чтобы целые стресс-эпизоды (включая списание долга KelpDAO 2026-05-06) не разрезались.
TRAIN_START_DATE      = date(2023, 1, 27)
TRAIN_START_BLOCK     = 16_494_436   # 2023-01-27 00:00:11 UTC (запуск Aave v3 Core)
VALIDATION_FROM_DATE  = date(2025, 10, 1)
VALIDATION_FROM_BLOCK = 23_479_244   # 2025-10-01 00:00:11 UTC
TEST_FROM_DATE        = date(2026, 5, 15)
TEST_FROM_BLOCK       = 25_096_820   # 2026-05-15 00:00:11 UTC
HISTORY_END_DATE      = date(2026, 11, 8)
HISTORY_END_BLOCK     = 26_371_184   # исключающая граница локальной выгрузки

EXCLUDED_ADDRESSES_PATH = DATA / "external" / "excluded_addresses.json"

# Каталог ключевых стресс-эпизодов с привязкой к выборке для проверки отсутствия разрезов.
STRESS_EPISODES = (
    {"id": "usdc_depeg_2023_03",   "start": date(2023, 3, 11),  "end": date(2023, 3, 12),  "kind": "bank_run",          "split": "train"},
    {"id": "crash_2024_08_05",     "start": date(2024, 8, 5),   "end": date(2024, 8, 6),   "kind": "price_shock",       "split": "train"},
    {"id": "crash_2025_02_03",     "start": date(2025, 2, 3),   "end": date(2025, 2, 4),   "kind": "price_shock",       "split": "train"},
    {"id": "crash_2025_04_06",     "start": date(2025, 4, 6),   "end": date(2025, 4, 8),   "kind": "price_shock",       "split": "train"},
    {"id": "crash_2025_10_10",     "start": date(2025, 10, 10), "end": date(2025, 10, 12), "kind": "price_shock",       "split": "validation"},
    {"id": "crash_2025_11_04",     "start": date(2025, 11, 4),  "end": date(2025, 11, 5),  "kind": "price_shock",       "split": "validation"},
    {"id": "crash_2026_01_31",     "start": date(2026, 1, 31),  "end": date(2026, 2, 6),   "kind": "price_shock",       "split": "validation"},
    {"id": "kelpdao_2026_04_18",   "start": date(2026, 4, 18),  "end": date(2026, 5, 7),   "kind": "bank_run",          "split": "validation"},
    {"id": "crash_2026_06_05",     "start": date(2026, 6, 5),   "end": date(2026, 6, 6),   "kind": "price_shock",       "split": "test"},
    {"id": "binance_2026_10_29",   "start": date(2026, 10, 29), "end": date(2026, 10, 31), "kind": "governance_freeze", "split": "test"},
)


# Определяем выборку по дате для проверки границ стресс-эпизодов.
def split_for_date(day):
    if day < VALIDATION_FROM_DATE:
        return "train"
    if day < TEST_FROM_DATE:
        return "validation"
    return "test"


# Загружаем и валидируем список адресов эксплойтеров из JSON.
def load_excluded_addresses(path=EXCLUDED_ADDRESSES_PATH):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл списка исключений: {path}")
    payload   = json.loads(path.read_text(encoding="utf-8"))
    addresses = set()
    for incident in payload.get("incidents", []):
        for entry in incident.get("addresses", []):
            raw = entry["address"].strip().lower()
            if not ADDRESS_RE.match(raw):
                raise ValueError(f"Некорректный Ethereum-адрес в {path}: {entry['address']}")
            addresses.add(raw)
    return frozenset(addresses)


# Формируем воспроизводимый блок метаданных протокола и исключений для manifest.json.
def protocol_manifest(excluded_path=None):
    info = {
        "protocol_version": PROTOCOL_VERSION,
        "validation_from_date": VALIDATION_FROM_DATE.isoformat(),
        "validation_from_block": VALIDATION_FROM_BLOCK,
        "test_from_date": TEST_FROM_DATE.isoformat(),
        "test_from_block": TEST_FROM_BLOCK,
    }
    if excluded_path is not None:
        resolved = Path(excluded_path).resolve()
        rel_path = resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else resolved.as_posix()
        digest   = hashlib.sha256(resolved.read_bytes()).hexdigest()
        info.update({
            "excluded_addresses_file": rel_path,
            "excluded_addresses_count": len(load_excluded_addresses(resolved)),
            "excluded_addresses_sha256": digest,
        })
    return info
