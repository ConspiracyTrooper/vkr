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
HISTORY  = ["prior_quarters", *[f"prior_share_{c}" for c in COUNTS]]
TURNOVER = pl.sum_horizontal([pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(0) for c in VOLUMES])
MAX_ITERATIONS = 1000


# При неполной долларовой оценке суммируем только известные категории операций.
def matrix(frame, features=FEATURES):
    if "prior_quarters" in features:
        # Текущий квартал уже описан основными признаками. Доли считаем по более ранним наблюдениям адреса.
        n     = pl.col("quarter").cum_count().over("user", order_by="quarter") - 1
        frame = frame.with_columns(n.alias("prior_quarters"))
        for count in COUNTS:
            active = (pl.col(count) > 0).cast(pl.UInt32)
            past   = active.cum_sum().over("user", order_by="quarter") - active
            frame  = frame.with_columns((past / pl.col("prior_quarters").clip(lower_bound=1)).alias(f"prior_share_{count}"))
    raw = frame.with_columns(TURNOVER.alias("priced_turnover")).select(features).to_numpy()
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
    for iteration in range(1, MAX_ITERATIONS + 1):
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
    else:
        raise RuntimeError(f"Центры не сошлись за {MAX_ITERATIONS} итераций: {method}, k={k}, seed={seed}, сдвиг {shift:.6g}")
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
    # Пропуск всего квартала и правый край выборки оставляют цель неизвестной для всех адресов.
    origins = frame.with_row_index("origin").with_columns(pl.col("quarter").dt.offset_by("1q").alias("effective"))
    pairs   = origins.filter(pl.col("effective").is_in(frame["quarter"].unique().implode())).join(
        future, on=["user", "effective"], how="left", validate="1:1", maintain_order="left",
    )
    counts = pairs.select(pl.col(f"next_{c}").fill_null(0) for c in COUNTS).to_numpy()
    usd    = pairs.select(pl.when(pl.col("observed").is_null()).then(0)
                          .otherwise(pl.col(f"next_{v}")).alias(v) for v in VOLUMES).to_numpy()
    usd    = np.where(np.isfinite(usd), usd, np.nan)
    flags  = np.column_stack((counts > 0, counts.sum(axis=1) == 0))
    return pairs["origin"].to_numpy(), pairs["effective"].to_numpy(), flags, usd


# Средние по типам оцениваем на тренировочных парах. Маскируем выходы с неизвестной ценой.
def mean_by_type(weights, values):
    valid = np.isfinite(values)
    return (weights.T @ np.where(valid, values, 0)) / np.maximum(weights.T @ valid.astype(float), 1e-12)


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
    frame = pl.scan_parquet(OUT / "profiles.parquet").filter(pl.col("quarter") < TEST).collect()
    train = (frame["quarter"] < VALID).to_numpy()
    scored, effective, flags, usd = targets(frame)
    # Сравнение моделей требует пар с наблюдаемыми исходами во всех четырёх кварталах 2025 года.
    expected = np.arange(np.datetime64(VALID, "M"), np.datetime64(TEST, "M"), np.timedelta64(3, "M"))
    if not np.array_equal(np.unique(effective[effective >= np.datetime64(VALID)]), expected):
        raise ValueError("Для валидации нужны профили за IV квартал 2024 года и все четыре квартала 2025 года")
    if not (effective < np.datetime64(VALID)).any():
        raise ValueError("Нет соседних обучающих кварталов для оценки вероятностей до валидации")
    outcomes  = effective, flags, usd
    benchmark = evaluate(np.ones((len(scored), 1)), *outcomes)[0]
    scores    = [dict(feature_set="quarter", method="global", k=1, **row) for row in benchmark]
    winner    = None
    best      = np.inf
    # Меняем за раз одно условие: число центров на прежних признаках или историю при фиксированном k.
    quarter_grid = [(k, "hard") for k in range(2, 25)] + [(k, "fuzzy") for k in range(2, 13)]
    for feature_set, features, grid in (("quarter", FEATURES, quarter_grid), ("history", FEATURES + HISTORY, [(12, "hard")])):
        raw     = matrix(frame, features)
        cap     = np.maximum(1, np.quantile(raw[train], 0.995, axis=0))
        clipped = np.minimum(raw, cap)
        scale   = np.maximum(0.5, clipped[train].std(axis=0))
        x       = np.ascontiguousarray(clipped / scale)
        norms   = (x**2).sum(axis=1, keepdims=True)
        fit_x, fit_n     = x[train], norms[train]
        check_x, check_n = x[scored], norms[scored]
        for k, method in grid:
            fits = {seed: fit(fit_x, fit_n, k, method, seed) for seed in (17, 83)}
            seed = min(fits, key=lambda s: fits[s][0])
            _, centers, iterations, shift = fits[seed]
            # Сохраняем сдвиги обоих стартов, чтобы порог можно было проверить по отчёту.
            diagnostics = dict(selected_seed=seed, iterations_17=fits[17][2], shift_17=fits[17][3],
                               iterations_83=fits[83][2], shift_83=fits[83][3])
            weights = memberships(distances(check_x, check_n, centers), method)
            rows, rates, means = evaluate(weights, *outcomes)
            score = np.mean([row["brier"] for row in rows])
            scores.extend(dict(feature_set=feature_set, method=method, k=k, **row, **diagnostics) for row in rows)
            print(feature_set, k, method, iterations, round(shift, 5), round(score, 7), flush=True)
            if score < best:
                best   = score
                winner = dict(method=method, k=k, features=features, cap=cap.tolist(), scale=scale.tolist(),
                              centers=centers.tolist(), probabilities=rates.tolist(), mean_usd=means.tolist(),
                              actions=[*COUNTS, "idle"], fit_before=str(VALID), validation_before=str(TEST))
    # Сохраняем геометрию модели и результаты всех проверенных вариантов.
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "model.json").write_text(json.dumps(winner, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pl.DataFrame(scores).write_csv(RESULTS / "validation.csv")
    assign(pl.read_parquet(OUT / "profiles.parquet"), winner)


# Применяем замороженную модель; отчёт о типах описывает только обучающие кварталы.
def assign(frame, model):
    x       = np.minimum(matrix(frame, model["features"]), model["cap"]) / model["scale"]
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
        *[pl.col(c).filter(pl.col("weeks_seen") > 0).median().alias(f"median_{c}") for c in ["supply_weekly", "debt_weekly"]],
        *[pl.col(c).median().alias(f"median_{c}") for c in ["active_days", *COUNTS]],
        (pl.col("debt_weekly") > 1).mean().alias("share_weekly_debt_over_1usd"),
        TURNOVER.median().alias("median_priced_turnover"),
    ).sort("type_id")
    summary.write_csv(RESULTS / "types.csv")


if __name__ == "__main__":
    run()
