"""Жёсткие и смешанные квартальные типы адресов. Запуск: python -m aave_sim.clustering."""

import json
from datetime import date

import numpy as np
import polars as pl

from aave_sim.cluster_profiles import COUNTS, OUT, VOLUMES
from aave_sim.paths import ROOT

RESULTS  = ROOT / "results" / "clustering"
VALID    = date(2025, 1, 1)
TEST     = date(2026, 1, 1)
FEATURES = [*COUNTS, "active_days", "for_others", "weeks_seen", "supply_weekly", "debt_weekly",
            "liquidations_done", "flash_initiated", "emode_changes", "priced_turnover"]


# При неполной долларовой оценке суммируем только известные категории операций.
def matrix(frame):
    turnover = pl.sum_horizontal(VOLUMES).alias("priced_turnover")
    raw      = frame.with_columns(turnover).select(FEATURES).to_numpy()
    assert np.isfinite(raw).all() and (raw >= 0).all()
    return np.ascontiguousarray(np.log1p(raw))


# Избегаем матрицы размера «адреса × типы × признаки».
def distances(x, norms, centers):
    return np.maximum(norms + np.sum(centers**2, axis=1) - 2 * (x @ centers.T), 0)


# При m=2 веса обратно пропорциональны квадрату расстояния; совпавшие центры делят вес.
def memberships(squared, method):
    if method == "hard":
        return np.eye(squared.shape[1])[squared.argmin(axis=1)]
    exact   = squared <= 1e-12
    weights = 1 / np.maximum(squared, 1e-12)
    hit     = exact.any(axis=1)
    weights[hit] = exact[hit]
    return weights / weights.sum(axis=1, keepdims=True)


# Инициализируем по k-means++, чередуем назначения и центры до малого сдвига.
def fit(x, norms, k, method, seed):
    rng     = np.random.default_rng(seed)
    centers = [x[rng.integers(len(x))]]
    nearest = np.full(len(x), np.inf)
    for _ in range(1, k):
        nearest = np.minimum(nearest, ((x - centers[-1]) ** 2).sum(axis=1))
        mass = nearest.sum()
        if mass == 0:
            raise ValueError(f"Меньше {k} различных профилей для выбора центров")
        centers.append(x[rng.choice(len(x), p=nearest / mass)])
    centers = np.array(centers)
    for iteration in range(1, 151):
        squared = distances(x, norms, centers)
        weights = memberships(squared, method)
        if method == "fuzzy":
            weights *= weights
        mass = weights.sum(axis=0)
        if np.any(mass == 0):
            raise ValueError("Пустой центр при обучении")
        updated = (weights.T @ x) / mass[:, None]
        shift   = np.linalg.norm(updated - centers, axis=1).max()
        centers = updated
        if shift < 0.001:
            break
    squared = distances(x, norms, centers)
    weights = memberships(squared, method)
    power   = 2 if method == "fuzzy" else 1
    return (weights**power * squared).sum(), centers, iteration, float(shift)


# Отсутствие адреса в следующем полном квартале означает ноль операций по истории пула.
def targets(frame):
    future = frame.select(
        "user", pl.col("quarter").alias("effective"), pl.lit(True).alias("observed"),
        *[pl.col(c).alias(f"next_{c}") for c in COUNTS + VOLUMES],
    )
    pairs = frame.with_columns(pl.col("quarter").dt.offset_by("1q").alias("effective")).join(
        future, on=["user", "effective"], how="left", validate="1:1", maintain_order="left",
    )
    counts = pairs.select(pl.col(f"next_{c}").fill_null(0) for c in COUNTS).to_numpy()
    usd    = pairs.select(pl.when(pl.col("observed").is_null()).then(0)
                          .otherwise(pl.col(f"next_{v}")).alias(v) for v in VOLUMES).to_numpy()
    flags  = np.column_stack((counts > 0, counts.sum(axis=1) == 0))
    return pairs["effective"].to_numpy(), flags, usd


# Средние по типам оцениваем на тренировочных парах. Маскируем выходы с неизвестной ценой.
def mean_by_type(weights, values):
    valid = np.isfinite(values)
    return (weights.T @ np.nan_to_num(values)) / np.maximum(weights.T @ valid.astype(float), 1e-12)


# Подбираем вероятности под фактическую смесь весов, минимизируя Brier на обучающих парах.
def fit_probabilities(weights, flags):
    gram  = weights.T @ weights
    cross = weights.T @ flags.astype(float)
    step  = 1 / np.linalg.eigvalsh(gram)[-1]
    rates = mean_by_type(weights, flags.astype(float))
    for _ in range(5000):
        updated = np.clip(rates - step * (gram @ rates - cross), 0, 1)
        if np.max(np.abs(updated - rates)) < 1e-8:
            return updated
        rates = updated
    return rates


# Одинаковый вес четырём валидационным кварталам и каждому исходу внутри квартала.
def evaluate(weights, effective, flags, usd):
    train = effective < np.datetime64(VALID)
    rates = fit_probabilities(weights[train], flags[train])
    means = mean_by_type(weights[train], usd[train])
    rows  = []
    for quarter in np.unique(effective[~train]):
        mask   = effective == quarter
        probs  = weights[mask] @ rates
        amount = weights[mask] @ means
        brier  = ((probs - flags[mask]) ** 2).mean(axis=0)
        mae    = np.nanmean(np.abs(amount - usd[mask]), axis=0)
        row    = dict(quarter=str(quarter), n=int(mask.sum()), brier=float(brier.mean()), mae_usd=float(mae.mean()))
        row.update(zip([f"brier_{c}" for c in [*COUNTS, "idle"]], brier.tolist()))
        row.update(zip([f"mae_{c}" for c in VOLUMES], mae.tolist()))
        rows.append(row)
    return rows, rates, means


# Учим преобразования и центры на 2023–2024. Вариант выбираем по результатам 2025 года.
def run():
    frame   = pl.read_parquet(OUT / "profiles.parquet").filter(pl.col("quarter") < TEST)
    raw     = matrix(frame)
    train   = (frame["quarter"] < VALID).to_numpy()
    cap     = np.maximum(1, np.quantile(raw[train], 0.995, axis=0))
    clipped = np.minimum(raw, cap)
    scale   = np.maximum(0.5, clipped[train].std(axis=0))
    x       = np.ascontiguousarray(clipped / scale)
    norms   = (x**2).sum(axis=1, keepdims=True)
    fit_x   = x[train]
    fit_n   = norms[train]
    effective, flags, usd = targets(frame)
    # Правый край 2025 года не имеет следующей цели в рабочем наборе.
    scored    = effective < np.datetime64(TEST)
    check_x   = x[scored]
    check_n   = norms[scored]
    outcomes  = effective[scored], flags[scored], usd[scored]
    benchmark = evaluate(np.ones((scored.sum(), 1)), *outcomes)[0]
    scores    = [dict(method="global", k=1, **row) for row in benchmark]
    winner    = None
    best      = np.inf
    for k in range(2, 13):
        for method in ("hard", "fuzzy"):
            fits = [fit(fit_x, fit_n, k, method, seed) for seed in (17, 83)]
            _, centers, iterations, shift = min(fits, key=lambda result: result[0])
            weights = memberships(distances(check_x, check_n, centers), method)
            rows, rates, means = evaluate(weights, *outcomes)
            score = np.mean([row["brier"] for row in rows])
            scores.extend(dict(method=method, k=k, **row) for row in rows)
            print(k, method, iterations, round(shift, 5), round(score, 7), flush=True)
            if score < best:
                best   = score
                winner = dict(method=method, k=k, features=FEATURES, cap=cap.tolist(), scale=scale.tolist(),
                              centers=centers.tolist(), probabilities=rates.tolist(), mean_usd=means.tolist(),
                              actions=[*COUNTS, "idle"], fit_before=str(VALID), validation_before=str(TEST))
    # Сохраняем геометрию модели и результаты всех проверенных вариантов.
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "model.json").write_text(json.dumps(winner, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pl.DataFrame(scores).write_csv(RESULTS / "validation.csv")
    assign(pl.read_parquet(OUT / "profiles.parquet"), winner)


# Применяем замороженную модель; отчёт о типах описывает только обучающие кварталы.
def assign(frame, model):
    x       = np.minimum(matrix(frame), model["cap"]) / model["scale"]
    squared = distances(x, (x**2).sum(axis=1, keepdims=True), np.array(model["centers"]))
    weights = memberships(squared, model["method"])
    assert np.allclose(weights.sum(axis=1), 1)
    labels = 1 + weights.argmax(axis=1)
    tagged = frame.with_columns(pl.Series("type_id", labels))
    detail = tagged.select(
        "user", "quarter", pl.col("quarter").dt.offset_by("1q").alias("valid_from"),
        pl.col("quarter").dt.offset_by("2q").alias("valid_until"), "type_id",
        (pl.col("liquidations_done") > 0).alias("was_liquidator"),
        (pl.col("flash_initiated") > 0).alias("was_flash_initiator"),
        (pl.col("flash_received") > 0).alias("was_flash_receiver"),
    )
    if model["method"] == "fuzzy":
        detail = detail.with_columns([pl.Series(f"weight_{i+1}", w) for i, w in enumerate(weights.T)])
    detail.write_parquet(OUT / "assignments.parquet")
    summary = tagged.filter(pl.col("quarter") < VALID).group_by("type_id").agg(
        pl.len().alias("rows"), pl.col("user").n_unique().alias("addresses"),
        (pl.sum_horizontal(COUNTS) == 0).mean().alias("idle_share"),
        *[(pl.col(c) > 0).mean().alias(f"share_{c}") for c in [*COUNTS, "for_others", "weeks_seen",
           "liquidations_done", "flash_initiated", "flash_received", "emode_changes"]],
        *[pl.col(c).median().alias(f"median_{c}") for c in ["supply_weekly", "debt_weekly", "active_days", *COUNTS]],
        (pl.col("debt_weekly") > 1).mean().alias("share_weekly_debt_over_1usd"),
        pl.sum_horizontal(VOLUMES).median().alias("median_priced_turnover"),
    ).sort("type_id")
    summary.write_csv(RESULTS / "types.csv")


if __name__ == "__main__":
    run()
