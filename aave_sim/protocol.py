"""Единый протокол эксперимента: временные границы выборок, стресс-эпизоды и исключения."""

import hashlib
import json
import re
from datetime import date
from pathlib import Path

from .paths import DATA, ROOT

PROTOCOL_VERSION = "1.1"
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


# Зафиксированные параметры расчёта системных метрик и стохастических прогонов (T0.2).
SIMULATION_PARAMS = {
    "deficit_util_threshold":      0.95,         # основной порог дефицита ликвидности \bar{u} в (1.19)
    "critical_util_threshold":     0.99,         # критический порог дефицита (практическая блокировка вывода)
    "liq_window_stress_hours":     1.0,          # окно h в (1.20) для стресс-эпизодов
    "liq_window_calm_hours":       24.0,         # окно h в (1.20) для спокойных периодов
    "validation_runs":             30,           # число прогонов R на валидации и финальном тесте
    "stress_test_runs":            100,          # число прогонов R в искусственных стресс-тестах
    "var_alphas":                  (0.95, 0.99), # уровни доверия для VaR_\alpha в (1.25)
    "predictive_interval":         0.95,         # ширина предиктивного интервала по прогонам
    "aggregation":                 "median",     # робастная сводка ансамбля прогонов при тяжёлых хвостах
    "min_metrics_beat_baselines":  3,            # мин. число системных метрик с превосходством над бейзлайнами
}

# Зафиксированные допуски \varepsilon_m критерия реалистичности (1.37) до подбора моделей (T0.2).
REALISM_THRESHOLDS = {
    "liquidation_volume_rel_err":    0.25,  # относительная ошибка суммарного объёма ликвидаций <= 25%
    "liquidation_peak_shift_hours":  1.0,   # сдвиг момента пика V(t, t+h) <= 1 ч (в стресс-окне)
    "deficit_duration_abs_hours":    2.0,   # абсолютный минимум допуска для \tau_r: max(2 ч, 25%)
    "deficit_duration_rel_err":      0.25,  # относительная часть допуска для \tau_r
    "utilization_mae":               0.05,  # MAE траектории загрузки U_r(t) <= 0.05 (5 п.п.)
    "min_liquidity_rel_err":         0.20,  # относительная ошибка \min_t L_r(t) <= 20%
    "ks_liquidation_size":           0.15,  # статистика KS (1.35) для размеров ликвидаций <= 0.15
    "ks_liquidation_delay":          0.15,  # статистика KS (1.35) для задержек ликвидаций <= 0.15
    "net_flow_wape":                 0.30,  # WAPE чистых устойчивых потоков (net_persistent) <= 30%
    "bad_debt_pool_share_when_zero": 0.001, # B^{sim}(T) / D_{pool} <= 0.1% при B^{obs}(T) = 0
    "bad_debt_rel_err":              0.30,  # относительная ошибка B(T) <= 30% при B^{obs}(T) > 0
}

# Прямые скалярные метрики критерия (1.37), проверяемые неравенством value <= limit.
DIRECT_REALISM_METRICS = (
    "liquidation_volume_rel_err",
    "liquidation_peak_shift_hours",
    "utilization_mae",
    "min_liquidity_rel_err",
    "ks_liquidation_size",
    "ks_liquidation_delay",
    "net_flow_wape",
)


# Вычисляем допуск для длительности дефицита \tau_r: max(2 ч, 25% от наблюдаемого \tau_r).
def deficit_duration_limit(obs_hours, thresholds=REALISM_THRESHOLDS):
    if obs_hours < 0:
        raise ValueError(f"Наблюдаемая длительность дефицита не может быть отрицательной: {obs_hours}")
    return max(thresholds["deficit_duration_abs_hours"], thresholds["deficit_duration_rel_err"] * obs_hours)


# Проверяем критерий реалистичности (1.37) по вычисленным расхождениям системных метрик.
def evaluate_realism(metrics, thresholds=REALISM_THRESHOLDS):
    checks = {}
    failed = []

    # Проверяем прямые скалярные метрики из словаря metrics.
    for name in DIRECT_REALISM_METRICS:
        if name not in metrics or metrics[name] is None:
            continue
        value  = float(metrics[name])
        limit  = float(thresholds[name])
        passed = value <= limit
        checks[name] = {"value": value, "limit": limit, "passed": passed}
        if not passed:
            failed.append(name)

    # Проверяем длительность дефицита \tau_r по комбинированному допуску max(2 ч, 25%).
    if "deficit_duration_sim_hours" in metrics and "deficit_duration_obs_hours" in metrics:
        sim_h  = float(metrics["deficit_duration_sim_hours"])
        obs_h  = float(metrics["deficit_duration_obs_hours"])
        diff   = abs(sim_h - obs_h)
        limit  = deficit_duration_limit(obs_h, thresholds)
        passed = diff <= limit
        checks["deficit_duration"] = {"value": diff, "limit": limit, "passed": passed}
        if not passed:
            failed.append("deficit_duration")

    # Проверяем непокрытый долг B(T): относительный допуск при B^{obs} > 0, доля от долга пула при B^{obs} = 0.
    if "bad_debt_sim" in metrics and "bad_debt_obs" in metrics:
        sim_b = float(metrics["bad_debt_sim"])
        obs_b = float(metrics["bad_debt_obs"])
        if obs_b > 0:
            value  = abs(sim_b - obs_b) / obs_b
            limit  = float(thresholds["bad_debt_rel_err"])
            passed = value <= limit
            checks["bad_debt_rel_err"] = {"value": value, "limit": limit, "passed": passed}
            if not passed:
                failed.append("bad_debt_rel_err")
        else:
            pool_debt = float(metrics.get("total_pool_debt", 0.0))
            if pool_debt <= 0:
                raise ValueError("При bad_debt_obs == 0 необходимо передать положительный total_pool_debt")
            value  = abs(sim_b) / pool_debt
            limit  = float(thresholds["bad_debt_pool_share_when_zero"])
            passed = value <= limit
            checks["bad_debt_pool_share"] = {"value": value, "limit": limit, "passed": passed}
            if not passed:
                failed.append("bad_debt_pool_share")

    # Проверяем требование превосходства обученных агентов над бейзлайнами, если передано.
    if "metrics_beating_baselines" in metrics and metrics["metrics_beating_baselines"] is not None:
        count  = int(metrics["metrics_beating_baselines"])
        limit  = int(SIMULATION_PARAMS["min_metrics_beat_baselines"])
        passed = count >= limit
        checks["baselines_dominance"] = {"value": count, "limit": limit, "passed": passed}
        if not passed:
            failed.append("baselines_dominance")

    return {"passed": len(failed) == 0 and len(checks) > 0, "checks": checks, "failed": failed}
