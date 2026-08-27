"""Python translation of Dataset S4 from Ye et al. (2015), PNAS.

Derived from software Copyright © 2014 The Regents of the University of California.
See LICENSE_ORIGINAL.txt for the required notice and terms.

Equation-free mechanistic ecosystem forecasting using empirical dynamic modeling.

This module translates the analysis logic in pnas.1417063112.sd04.txt to Python.
It implements the historical EDM calculations directly with NumPy/SciPy and uses
a direct posterior sampler for the Bayesian Ricker models, avoiding JAGS/PyJAGS.
It is designed to run natively in a standard Anaconda/Jupyter environment.

Important reproducibility note
------------------------------
The original publication used R 3.0.2, the historical ha0ye/rEDM code, rjags,
and JAGS 3.2.0. This translation targets the same likelihood and priors with a
direct sampler, but bit-for-bit numerical identity is not expected. The bundled
validation routine compares results against the published Table 1 values.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import pickle
import platform
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from scipy import optimize as scipy_optimize


ENV_NAMES = [
    "D_max", "D_apr", "D_may", "D_jun",
    "ET_apr", "ET_may", "ET_jun",
    "PT_apr", "PT_may", "PT_jun", "PT_jul",
    "PDO_win",
]
DISCHARGE_NAMES = ["D_max", "D_apr", "D_may", "D_jun"]
TEMPERATURE_NAMES = [
    "ET_apr", "ET_may", "ET_jun",
    "PT_apr", "PT_may", "PT_jun", "PT_jul",
]
PDO_NAMES = ["PDO_win"]

STOCK_ORDER = [
    "Birkenhead", "Chilko", "Early Stuart", "Late Shuswap", "Late Stuart",
    "Quesnel", "Seymour", "Stellako", "Weaver",
]

DEFAULT_THETAS = np.array([
    0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3,
    0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0,
])

RICKER_MODEL = r"""
model {
    for (i in 1:length(recruits)) {
        y[i] <- alpha - beta * spawners[i] + log(spawners[i])
        recruits[i] ~ dlnorm(y[i], tau_r)
    }
    alpha ~ dnorm(0, 1e-6)
    beta ~ dnorm(0, 1e-6)
    tau_r ~ dgamma(0.001, 0.001)
    sigma <- pow(tau_r, -2)
}
"""

RICKER_ENV_MODEL = r"""
model {
    for (i in 1:length(recruits)) {
        y[i] <- alpha - beta * spawners[i] + log(spawners[i]) + g * env[i]
        recruits[i] ~ dlnorm(y[i], tau_r)
    }
    g ~ dnorm(0, 1e-6)
    alpha ~ dnorm(0, 1e-6)
    beta ~ dnorm(0, 1e-6)
    tau_r ~ dgamma(0.001, 0.001)
    sigma <- pow(tau_r, -2)
}
"""

PUBLISHED_TABLE_1 = pd.DataFrame([
    ("Birkenhead", "Ricker", "S, ET_jun", 57, -0.111, 0.251),
    ("Birkenhead", "EDM", "S", 57, 0.156, 0.259),
    ("Chilko", "Ricker", "S, ET_may", 57, 0.268, 0.825),
    ("Chilko", "EDM", "S", 57, 0.264, 0.839),
    ("Early Stuart", "Ricker", "S, ET_apr", 57, 0.737, 0.172),
    ("Early Stuart", "EDM", "S, D_apr, D_jun", 57, 0.878, 0.140),
    ("Late Shuswap", "Ricker", "S, ET_jun", 57, 0.875, 0.842),
    ("Late Shuswap", "EDM", "S, D_may, PT_jul", 57, 0.923, 0.821),
    ("Late Stuart", "Ricker", "S, D_jun", 56, 0.552, 0.423),
    ("Late Stuart", "EDM", "S, D_jun, ET_apr", 56, 0.783, 0.250),
    ("Quesnel", "Ricker", "S, ET_jun", 57, 0.387, 2.057),
    ("Quesnel", "EDM", "S, PT_may, PDO_win", 57, 0.861, 0.729),
    ("Seymour", "Ricker", "S, PT_apr", 57, 0.571, 0.076),
    ("Seymour", "EDM", "S, PT_jul", 57, 0.734, 0.065),
    ("Stellako", "Ricker", "S, ET_may", 57, 0.191, 0.250),
    ("Stellako", "EDM", "S, PT_apr, PDO_win", 57, 0.531, 0.217),
    ("Weaver", "Ricker", "S, PDO_win", 39, -0.094, 0.215),
    ("Weaver", "EDM", "S, D_apr, D_may", 39, 0.573, 0.176),
], columns=["stock", "model", "predictors", "N", "rho", "MAE"])


@dataclass(frozen=True)
class Paths:
    project_dir: Path
    data_dir: Path
    output_dir: Path
    figures_dir: Path
    tables_dir: Path
    cache_dir: Path

    @classmethod
    def create(cls, project_dir: str | Path, data_dir: str | Path | None = None,
               output_dir: str | Path | None = None) -> "Paths":
        project = Path(project_dir).resolve()
        data = Path(data_dir).resolve() if data_dir else project / "data"
        output = Path(output_dir).resolve() if output_dir else project / "outputs"
        figures = output / "figures"
        tables = output / "tables"
        cache = output / "cache"
        for p in (data, output, figures, tables, cache):
            p.mkdir(parents=True, exist_ok=True)
        return cls(project, data, output, figures, tables, cache)


# ---------------------------------------------------------------------------
# General utilities
# ---------------------------------------------------------------------------

def _r_sd(x: np.ndarray) -> float:
    """R-compatible sample standard deviation (ddof=1), ignoring NaN."""
    x = np.asarray(x, dtype=float)
    finite = np.isfinite(x)
    if finite.sum() < 2:
        return float("nan")
    return float(np.std(x[finite], ddof=1))


def normalize_array(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    mean = np.nanmean(values, axis=0)
    sd = np.nanstd(values, axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (values - mean) / sd


def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    arr = normalize_array(frame.to_numpy(dtype=float))
    return pd.DataFrame(arr, index=frame.index, columns=frame.columns)


def normalize_by_cycle_line(series: pd.Series | np.ndarray) -> pd.DataFrame:
    values = np.asarray(series, dtype=float)
    n = len(values)
    mu = np.full(n, np.nan, dtype=float)
    sigma = np.full(n, np.nan, dtype=float)
    z = np.full(n, np.nan, dtype=float)
    for k in range(4):
        idx = np.arange(k, n, 4)
        vals = values[idx]
        m = np.nanmean(vals)
        s = np.nanstd(vals, ddof=1)
        mu[idx] = m
        sigma[idx] = s
        with np.errstate(divide="ignore", invalid="ignore"):
            z[idx] = (vals - m) / s
    return pd.DataFrame({"ts": z, "mu": mu, "sigma": sigma})


def compute_stats(obs: Sequence[float], pred: Sequence[float]) -> dict[str, float]:
    obs_arr = np.asarray(obs, dtype=float)
    pred_arr = np.asarray(pred, dtype=float)
    valid = np.isfinite(obs_arr) & np.isfinite(pred_arr)
    n = int(valid.sum())
    if n < 2:
        rho = float("nan")
    else:
        rho = float(np.corrcoef(obs_arr[valid], pred_arr[valid])[0, 1])
    mae = float(np.mean(np.abs(obs_arr[valid] - pred_arr[valid]))) if n else float("nan")
    rmse = float(np.sqrt(np.mean((obs_arr[valid] - pred_arr[valid]) ** 2))) if n else float("nan")
    return {"N": n, "rho": rho, "mae": mae, "rmse": rmse}


def fourfold_segments(n: int) -> list[np.ndarray]:
    """Reproduce the segment boundaries produced by the R Dataset S4 code."""
    bounds = np.floor(np.arange(5) * n / 4.0).astype(int)
    return [np.arange(bounds[i], bounds[i + 1], dtype=int) for i in range(4)]


def save_pickle(obj: Any, path: Path) -> None:
    with path.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require_columns(frame: pd.DataFrame, required: Sequence[str], filename: str) -> None:
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"{filename} is missing required columns: {missing}")


def convert_xls_if_needed(paths: Paths) -> None:
    """Convert Datasets S1-S3 when CSV files are absent.

    The package ships with canonical names, but this also recognizes the original
    PNAS download names containing sd01, sd02, and sd03.
    """
    mapping = [
        ("sockeye_ret_data.csv", ["Dataset S1.xls", "*sd01*.xls"]),
        ("sockeye_data.csv", ["Dataset S2.xls", "*sd02*.xls"]),
        ("env_data.csv", ["Dataset S3.xls", "*sd03*.xls"]),
    ]
    for csv_name, patterns in mapping:
        csv_path = paths.data_dir / csv_name
        if csv_path.exists():
            continue
        candidates: list[Path] = []
        for pattern in patterns:
            candidates.extend(paths.data_dir.glob(pattern))
        candidates = sorted({c.resolve() for c in candidates if c.is_file()})
        if not candidates:
            continue
        xls_path = candidates[0]
        print(f"Converting {xls_path.name} -> {csv_name}")
        try:
            frame = pd.read_excel(xls_path, sheet_name=0, engine="xlrd")
        except ImportError as exc:
            raise RuntimeError("The Docker image should include xlrd; rebuild the image.") from exc
        frame.to_csv(csv_path, index=False)


def check_inputs(paths: Paths) -> dict[str, Path]:
    convert_xls_if_needed(paths)
    expected = {
        "returns": paths.data_dir / "sockeye_ret_data.csv",
        "stock": paths.data_dir / "sockeye_data.csv",
        "environment": paths.data_dir / "env_data.csv",
    }
    missing = [str(p) for p in expected.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "The Python translation needs all three supplemental datasets. Missing:\n  "
            + "\n  ".join(missing)
        )
    return expected


# ---------------------------------------------------------------------------
# Data preprocessing
# ---------------------------------------------------------------------------

def preprocess_stock(stock_df: pd.DataFrame) -> pd.DataFrame:
    df = stock_df.copy().reset_index(drop=True)
    df["rec45"] = df["rec4"] + df["rec5"]
    df["ret"] = df["rec4"] + df["rec5"].shift(1)

    for raw_name in ("rec45", "rec4", "rec5", "eff"):
        norm = normalize_by_cycle_line(df[raw_name])
        df[f"{raw_name}_n"] = norm["ts"].to_numpy()
        df[f"{raw_name}_mu"] = norm["mu"].to_numpy()
        df[f"{raw_name}_sigma"] = norm["sigma"].to_numpy()
    return df


def make_block(stock_df: pd.DataFrame, env_data: pd.DataFrame) -> pd.DataFrame:
    df = stock_df.copy()
    discharge = normalize_frame(env_data[DISCHARGE_NAMES])
    temperature = normalize_frame(env_data[TEMPERATURE_NAMES])
    pdo = normalize_frame(env_data[PDO_NAMES])

    env_index = pd.Index(env_data["year"].to_numpy())

    def aligned(norm_frame: pd.DataFrame, years: np.ndarray) -> np.ndarray:
        positions = env_index.get_indexer(years)
        out = np.full((len(years), norm_frame.shape[1]), np.nan, dtype=float)
        valid = positions >= 0
        out[valid, :] = norm_frame.to_numpy()[positions[valid], :]
        return out

    desired = df["yr"].to_numpy(dtype=int) + 2
    df.loc[:, DISCHARGE_NAMES] = aligned(discharge, desired)
    df.loc[:, TEMPERATURE_NAMES] = aligned(temperature, desired)

    desired_pdo = df["yr"].to_numpy(dtype=int) + 1
    df.loc[:, PDO_NAMES] = aligned(pdo, desired_pdo)
    return df


def preprocess_data(paths: Paths) -> dict[str, pd.DataFrame]:
    files = check_inputs(paths)
    data = pd.read_csv(files["stock"])
    env = pd.read_csv(files["environment"])

    require_columns(data, ["stk", "yr", "eff", "rec4", "rec5"], files["stock"].name)
    require_columns(env, ["year", *ENV_NAMES], files["environment"].name)

    # Preserve chronological ordering within each stock. The original R split()
    # retained row order and sorted group names.
    block_data: dict[str, pd.DataFrame] = {}
    names = sorted(data["stk"].dropna().astype(str).unique().tolist())
    for name in names:
        stock = data.loc[data["stk"].astype(str) == name].copy().reset_index(drop=True)
        if not np.all(np.diff(stock["yr"].to_numpy(dtype=float)) >= 0):
            raise ValueError(f"Rows for stock {name!r} are not chronologically ordered.")
        block_data[name] = make_block(preprocess_stock(stock), env)

    save_pickle(block_data, paths.cache_dir / "block_data.pkl")
    for name, frame in block_data.items():
        safe = name.replace(" ", "_").replace("/", "_")
        frame.to_csv(paths.cache_dir / f"block_{safe}.csv", index=False)

    checksums = []
    for path in files.values():
        checksums.append({"file": path.name, "sha256": file_sha256(path), "bytes": path.stat().st_size})
    pd.DataFrame(checksums).to_csv(paths.output_dir / "input_file_checksums.csv", index=False)
    return block_data


# ---------------------------------------------------------------------------
# Historical EDM implementation
# ---------------------------------------------------------------------------

def _simplex_weights(distances: np.ndarray) -> np.ndarray:
    if len(distances) == 0:
        return distances
    d1 = float(distances[0])
    if not np.isfinite(d1):
        return np.full_like(distances, np.nan)
    if d1 <= np.finfo(float).eps:
        zero = distances <= np.finfo(float).eps
        return zero.astype(float)
    return np.exp(-distances / d1)


def simplex_project(
    states: np.ndarray,
    targets: np.ndarray,
    lib_indices: Sequence[int],
    pred_indices: Sequence[int],
    n_neighbors: int,
    *,
    time_indices: np.ndarray | None = None,
    exclusion_radius: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simplex projection on an already constructed state matrix."""
    X = np.asarray(states, dtype=float)
    y = np.asarray(targets, dtype=float)
    lib = np.asarray(lib_indices, dtype=int)
    pred = np.asarray(pred_indices, dtype=int)
    times = np.arange(len(X), dtype=float) if time_indices is None else np.asarray(time_indices, dtype=float)

    predictions = np.full(len(X), np.nan, dtype=float)
    variances = np.full(len(X), np.nan, dtype=float)

    base_valid = np.isfinite(y[lib]) & np.all(np.isfinite(X[lib]), axis=1)
    lib_valid_base = lib[base_valid]

    for q in pred:
        if q < 0 or q >= len(X) or not np.all(np.isfinite(X[q])):
            continue
        candidates = lib_valid_base
        if exclusion_radius is not None:
            candidates = candidates[np.abs(times[candidates] - times[q]) > exclusion_radius]
        if len(candidates) < n_neighbors:
            continue
        distances = np.linalg.norm(X[candidates] - X[q], axis=1)
        order = np.argsort(distances, kind="mergesort")[:n_neighbors]
        nn = candidates[order]
        d = distances[order]
        w = _simplex_weights(d)
        denom = float(np.sum(w))
        if denom <= 0 or not np.isfinite(denom):
            continue
        pred_value = float(np.dot(w, y[nn]) / denom)
        predictions[q] = pred_value
        variances[q] = float(np.dot(w, (y[nn] - pred_value) ** 2) / denom)
    return predictions, variances


def block_simplex_fourfold(
    block: pd.DataFrame,
    target_column: str,
    columns: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    n = len(block)
    segments = fourfold_segments(n)
    predictions = np.full(n, np.nan, dtype=float)
    variances = np.full(n, np.nan, dtype=float)
    X = block[list(columns)].to_numpy(dtype=float)
    y = block[target_column].to_numpy(dtype=float)
    k = len(columns) + 1
    for fold, pred_idx in enumerate(segments):
        lib_idx = np.concatenate([seg for j, seg in enumerate(segments) if j != fold])
        p, v = simplex_project(X, y, lib_idx, pred_idx, k)
        predictions[pred_idx] = p[pred_idx]
        variances[pred_idx] = v[pred_idx]
    return predictions, variances


def _build_univariate_embedding(
    series: np.ndarray,
    segments: Sequence[tuple[int, int]],
    E: int,
    tau: int = 1,
    tp: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build lagged states without crossing any supplied segment boundary."""
    states: list[np.ndarray] = []
    targets: list[float] = []
    times: list[int] = []
    for start, end in segments:  # end is exclusive
        first_t = start + (E - 1) * tau
        last_t_exclusive = end - tp
        for t in range(first_t, last_t_exclusive):
            coords = np.array([series[t - j * tau] for j in range(E)], dtype=float)
            states.append(coords)
            targets.append(float(series[t + tp]))
            times.append(t)
    if not states:
        return np.empty((0, E)), np.empty(0), np.empty(0, dtype=int)
    return np.vstack(states), np.asarray(targets), np.asarray(times, dtype=int)


def simplex_univariate(
    series: Sequence[float],
    E_values: Iterable[int],
    *,
    segments: Sequence[tuple[int, int]] | None = None,
    tau: int = 1,
    tp: int = 1,
    exclusion_radius: int | None = 0,
) -> pd.DataFrame:
    x = np.asarray(series, dtype=float)
    segs = list(segments) if segments is not None else [(0, len(x))]
    rows = []
    for E in E_values:
        states, targets, times = _build_univariate_embedding(x, segs, int(E), tau=tau, tp=tp)
        all_idx = np.arange(len(states), dtype=int)
        preds, _ = simplex_project(
            states, targets, all_idx, all_idx, int(E) + 1,
            time_indices=times, exclusion_radius=exclusion_radius,
        )
        stat = compute_stats(targets, preds)
        rows.append({"E": int(E), "tau": tau, "tp": tp, "nn": int(E) + 1,
                     "num_pred": stat["N"], "rho": stat["rho"],
                     "mae": stat["mae"], "rmse": stat["rmse"]})
    return pd.DataFrame(rows)


def smap_project(
    states: np.ndarray,
    targets: np.ndarray,
    lib_indices: Sequence[int],
    pred_indices: Sequence[int],
    theta: float,
    *,
    time_indices: np.ndarray | None = None,
    exclusion_radius: int | None = None,
) -> np.ndarray:
    X = np.asarray(states, dtype=float)
    y = np.asarray(targets, dtype=float)
    lib = np.asarray(lib_indices, dtype=int)
    pred = np.asarray(pred_indices, dtype=int)
    times = np.arange(len(X), dtype=float) if time_indices is None else np.asarray(time_indices, dtype=float)
    out = np.full(len(X), np.nan, dtype=float)
    valid_lib = lib[np.isfinite(y[lib]) & np.all(np.isfinite(X[lib]), axis=1)]

    for q in pred:
        if not np.all(np.isfinite(X[q])):
            continue
        candidates = valid_lib
        if exclusion_radius is not None:
            candidates = candidates[np.abs(times[candidates] - times[q]) > exclusion_radius]
        if len(candidates) < X.shape[1] + 1:
            continue
        distances = np.linalg.norm(X[candidates] - X[q], axis=1)
        mean_distance = float(np.mean(distances))
        if theta == 0 or mean_distance <= np.finfo(float).eps:
            weights = np.ones(len(candidates), dtype=float)
        else:
            weights = np.exp(-float(theta) * distances / mean_distance)
        design = np.column_stack([np.ones(len(candidates)), X[candidates]])
        query = np.concatenate([[1.0], X[q]])
        sqrt_w = np.sqrt(weights)
        A = design * sqrt_w[:, None]
        b = y[candidates] * sqrt_w
        try:
            beta, *_ = np.linalg.lstsq(A, b, rcond=None)
        except np.linalg.LinAlgError:
            continue
        out[q] = float(query @ beta)
    return out


def smap_univariate(
    series: Sequence[float],
    E: int,
    *,
    thetas: Sequence[float] = DEFAULT_THETAS,
    segments: Sequence[tuple[int, int]] | None = None,
    tau: int = 1,
    tp: int = 1,
    exclusion_radius: int | None = 0,
) -> pd.DataFrame:
    x = np.asarray(series, dtype=float)
    segs = list(segments) if segments is not None else [(0, len(x))]
    states, targets, times = _build_univariate_embedding(x, segs, E, tau=tau, tp=tp)
    all_idx = np.arange(len(states), dtype=int)
    rows = []
    for theta in thetas:
        pred = smap_project(states, targets, all_idx, all_idx, float(theta),
                            time_indices=times, exclusion_radius=exclusion_radius)
        stat = compute_stats(targets, pred)
        rows.append({"E": E, "tau": tau, "tp": tp, "theta": float(theta),
                     "num_pred": stat["N"], "rho": stat["rho"],
                     "mae": stat["mae"], "rmse": stat["rmse"]})
    return pd.DataFrame(rows)


def run_simple_edm(block_data: Mapping[str, pd.DataFrame], paths: Paths) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    results: dict[str, pd.DataFrame] = {}
    stats_rows: list[dict[str, Any]] = []
    for name, stock_df in block_data.items():
        print(f"Simple EDM: {name}")
        valid = np.isfinite(stock_df["rec45"]) & np.isfinite(stock_df["eff"])
        df = stock_df.loc[valid].reset_index(drop=True)
        block = pd.DataFrame({
            "years": df["yr"], "eff": df["eff_n"],
            "rec4": df["rec4_n"], "rec5": df["rec5_n"],
        })
        rec4_n, _ = block_simplex_fourfold(block, "rec4", ["eff"])
        rec5_n, _ = block_simplex_fourfold(block, "rec5", ["eff"])
        rec4 = rec4_n * df["rec4_sigma"].to_numpy() + df["rec4_mu"].to_numpy()
        rec5 = rec5_n * df["rec5_sigma"].to_numpy() + df["rec5_mu"].to_numpy()
        forecast = rec4 + np.concatenate([[np.nan], rec5[:-1]])
        out = pd.DataFrame({"year": df["yr"].to_numpy(), "obs": df["ret"].to_numpy(), "pred": forecast})
        results[name] = out
        stat = compute_stats(out["obs"], out["pred"])
        stats_rows.append({**stat, "stk": name, "columns": "eff", "E": 1})

    stats_df = pd.DataFrame(stats_rows)
    save_pickle(results, paths.cache_dir / "results_univariate_EDM.pkl")
    stats_df.to_csv(paths.tables_dir / "stats_univariate_EDM.csv", index=False)
    return results, stats_df


def _candidate_edm_embeddings() -> list[tuple[str, ...]]:
    candidates: list[tuple[str, ...]] = []
    for size in (1, 2):
        for combo in itertools.combinations(ENV_NAMES, size):
            candidates.append(("eff", *combo))
    candidates.append(("eff",))
    return candidates


def run_multivariate_edm(block_data: Mapping[str, pd.DataFrame], paths: Paths) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    all_results: dict[str, pd.DataFrame] = {}
    filtered_stats: dict[str, pd.DataFrame] = {}
    candidates = _candidate_edm_embeddings()

    for name, stock_df in block_data.items():
        print(f"Multivariate EDM: {name}")
        valid = np.isfinite(stock_df["rec45"]) & np.isfinite(stock_df["eff"])
        df = stock_df.loc[valid].reset_index(drop=True)
        env = normalize_frame(stock_df[ENV_NAMES]).loc[valid].reset_index(drop=True)
        block = pd.DataFrame({
            "years": df["yr"], "eff": df["eff_n"],
            "rec4": df["rec4_n"], "rec5": df["rec5_n"],
        })
        block = pd.concat([block.reset_index(drop=True), env.reset_index(drop=True)], axis=1)

        output = pd.DataFrame({"year": df["yr"].to_numpy(), "obs": df["ret"].to_numpy()})
        stat_rows: list[dict[str, Any]] = []
        for cols in candidates:
            rec4_n, _ = block_simplex_fourfold(block, "rec4", cols)
            rec5_n, _ = block_simplex_fourfold(block, "rec5", cols)
            rec4 = rec4_n * df["rec4_sigma"].to_numpy() + df["rec4_mu"].to_numpy()
            rec5 = rec5_n * df["rec5_sigma"].to_numpy() + df["rec5_mu"].to_numpy()
            forecast = rec4 + np.concatenate([[np.nan], rec5[:-1]])
            label = ", ".join(cols)
            output[label] = forecast
            stat = compute_stats(output["obs"], forecast)
            stat_rows.append({**stat, "columns": label, "stk": name, "E": len(cols)})

        full_stats = pd.DataFrame(stat_rows)
        eff_only = full_stats.loc[full_stats["E"] == 1]
        one_env = full_stats.loc[full_stats["E"] == 2]
        if one_env["rho"].max() <= eff_only["rho"].iloc[0]:
            keep = full_stats.loc[full_stats["E"] <= 2].copy()
        else:
            best_one = one_env.loc[one_env["rho"].idxmax(), "columns"].split(", ")[1]
            two_env = full_stats.loc[full_stats["E"] == 3]
            two_env = two_env.loc[two_env["columns"].str.split(", ").apply(lambda x: best_one in x)]
            keep = pd.concat([eff_only, one_env, two_env], ignore_index=True)
        all_results[name] = output
        filtered_stats[name] = keep

    save_pickle(all_results, paths.cache_dir / "results_multivariate_EDM.pkl")
    save_pickle(filtered_stats, paths.cache_dir / "stats_multivariate_EDM.pkl")
    pd.concat(filtered_stats.values(), ignore_index=True).to_csv(paths.tables_dir / "stats_multivariate_EDM.csv", index=False)
    return all_results, filtered_stats


# ---------------------------------------------------------------------------
# Nonlinearity analysis
# ---------------------------------------------------------------------------

def _concatenate_stock_returns(block_data: Mapping[str, pd.DataFrame]) -> tuple[np.ndarray, list[tuple[int, int]]]:
    arrays = []
    segments: list[tuple[int, int]] = []
    last = 0
    for name in sorted(block_data):
        values = block_data[name]["ret"].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        values = (values - np.mean(values)) / np.std(values, ddof=1)
        arrays.append(values)
        segments.append((last, last + len(values)))
        last += len(values)
    return np.concatenate(arrays), segments


def compute_nonlinearity_aggregated(block_data: Mapping[str, pd.DataFrame], paths: Paths) -> dict[str, Any]:
    x, segments = _concatenate_stock_returns(block_data)
    simplex = simplex_univariate(x, range(1, 7), segments=segments, exclusion_radius=0)
    E = int(simplex.loc[simplex["rho"].idxmax(), "E"])
    smap = smap_univariate(x, E, segments=segments, exclusion_radius=0)
    theta = float(smap.loc[smap["rho"].idxmax(), "theta"])
    result = {"simplex": simplex, "E": E, "smap": smap, "theta": theta}
    save_pickle(result, paths.cache_dir / "results_nonlinearity_aggregated.pkl")
    simplex.to_csv(paths.tables_dir / "nonlinearity_aggregated_simplex.csv", index=False)
    smap.to_csv(paths.tables_dir / "nonlinearity_aggregated_smap.csv", index=False)
    return result


def _smap_delta_mae(x: np.ndarray, segments: Sequence[tuple[int, int]], E: int) -> float:
    output = smap_univariate(x, E, segments=segments, exclusion_radius=0)
    best = float(output["mae"].min())
    baseline = float(output.loc[np.isclose(output["theta"], 0), "mae"].iloc[0])
    return best - baseline


def test_nonlinearity_aggregated(
    block_data: Mapping[str, pd.DataFrame], paths: Paths,
    *, num_shuffles: int = 500, seed: int = 1234,
) -> dict[str, float]:
    x, segments = _concatenate_stock_returns(block_data)
    E = 4
    actual = _smap_delta_mae(x, segments, E)
    rng = np.random.default_rng(seed)

    # Shuffle independently within each stock segment, as in Dataset S4.
    null = np.empty(num_shuffles, dtype=float)
    for i in range(num_shuffles):
        shuffled = x.copy()
        for start, end in segments:
            shuffled[start:end] = rng.permutation(shuffled[start:end])
        null[i] = _smap_delta_mae(shuffled, segments, E)
    p = float((np.sum(null < actual) + 1) / num_shuffles)
    result = {"delta_mae": float(actual), "delta_mae_p": p}
    save_pickle({**result, "null_dist": null}, paths.cache_dir / "test_nonlinearity_aggregated.pkl")
    pd.DataFrame([result]).to_csv(paths.tables_dir / "nonlinearity_aggregated_test.csv", index=False)
    return result


def compute_nonlinearity_stock(
    block_data: Mapping[str, pd.DataFrame], paths: Paths,
    *, num_shuffles: int = 500, seed: int = 1234,
    resume: bool = True, force: bool = False,
) -> dict[str, dict[str, Any]]:
    """Compute stock-specific S-map nonlinearity tests with per-stock checkpoints.

    The mathematics is unchanged from the Dataset S4 translation. Checkpointing only
    prevents lost work if a notebook kernel or Docker container is interrupted.
    """
    final_cache = paths.cache_dir / "results_nonlinearity_stock.pkl"
    final_table = paths.tables_dir / "Table_S1_nonlinearity.csv"
    partial_cache = paths.cache_dir / "results_nonlinearity_stock.partial.pkl"
    partial_table = paths.tables_dir / "Table_S1_nonlinearity.partial.csv"

    if resume and not force and final_cache.exists() and final_table.exists():
        print("Stock nonlinearity outputs already complete; loading cached results.")
        return load_pickle(final_cache)

    if force:
        for path in (final_cache, final_table, partial_cache, partial_table):
            path.unlink(missing_ok=True)

    if resume and partial_cache.exists():
        results: dict[str, dict[str, Any]] = load_pickle(partial_cache)
        rows = (pd.read_csv(partial_table).to_dict("records")
                if partial_table.exists() else [])
        print(f"Resuming stock nonlinearity tests after {len(results)} completed stocks.")
    else:
        results = {}
        rows = []

    completed = set(results)
    rng = np.random.default_rng(seed)
    for name, stock_df in block_data.items():
        x = stock_df["ret"].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if name in completed:
            # Advance the generator exactly as the uninterrupted calculation would,
            # preserving the original random sequence for later stocks.
            for _ in range(num_shuffles):
                rng.permutation(x)
            print(f"Stock nonlinearity: {name} [cached]")
            continue
        print(f"Stock nonlinearity: {name}")
        simplex = simplex_univariate(x, range(1, 9), exclusion_radius=0)
        e_rho = int(simplex.loc[simplex["rho"].idxmax(), "E"])
        e_mae = int(simplex.loc[simplex["mae"].idxmin(), "E"])
        E = min(e_rho, e_mae)
        smap = smap_univariate(x, E, exclusion_radius=0)
        theta = float(smap.loc[smap["mae"].idxmin(), "theta"])
        delta = float(smap["mae"].min() - smap.loc[np.isclose(smap["theta"], 0), "mae"].iloc[0])
        null = np.empty(num_shuffles, dtype=float)
        for i in range(num_shuffles):
            null[i] = _smap_delta_mae(rng.permutation(x), [(0, len(x))], E)
        p_value = float((np.sum(null < delta) + 1) / num_shuffles)
        results[name] = {
            "simplex": simplex, "smap": smap, "E": E, "theta": theta,
            "delta_mae": delta, "delta_mae_p": p_value, "null_dist": null,
        }
        rows.append({
            "stock": name, "E": E, "theta": theta, "delta_mae": delta,
            "p_value": p_value, "significantly_nonlinear": p_value <= 0.05,
        })
        save_pickle(results, partial_cache)
        pd.DataFrame(rows).to_csv(partial_table, index=False)

    save_pickle(results, final_cache)
    pd.DataFrame(rows).to_csv(final_table, index=False)
    partial_cache.unlink(missing_ok=True)
    partial_table.unlink(missing_ok=True)
    return results


# ---------------------------------------------------------------------------
# Bayesian Ricker models via a direct posterior sampler
# ---------------------------------------------------------------------------
# The original Dataset S4 used JAGS.  For this Anaconda-native reproduction we
# target the same posterior distribution without requiring JAGS/PyJAGS.
#
# On the log scale the Ricker model is a Gaussian regression:
#
#   log(R_i) - log(S_i) = alpha - beta*S_i [+ g*U_i] + epsilon_i
#   epsilon_i ~ Normal(0, tau^-1)
#
# with the same independent priors as the JAGS code:
#   alpha, beta, g ~ Normal(0, precision=1e-6)
#   tau ~ Gamma(shape=0.001, rate=0.001)
#
# Conditional on tau, the regression coefficients are multivariate Normal.
# After integrating the coefficients, tau has a one-dimensional posterior.
# We sample tau by numerical inverse-CDF and then draw coefficients exactly
# from their conditional Normal distribution.  These are independent posterior
# draws, so no burn-in or convergence diagnostics are required.  Posterior
# medians should be extremely close to the original JAGS results, while the
# random sequence will not be bit-for-bit identical.


def _stable_seed_from_arrays(*arrays: np.ndarray, base_seed: int = 1234) -> int:
    h = hashlib.sha256()
    h.update(str(base_seed).encode("utf-8"))
    for arr in arrays:
        a = np.asarray(arr, dtype=np.float64)
        h.update(a.shape.__repr__().encode("utf-8"))
        h.update(np.ascontiguousarray(a).tobytes())
    return int.from_bytes(h.digest()[:8], "little") % (2**32 - 1)


def _direct_gaussian_regression_posterior(
    y: np.ndarray,
    X: np.ndarray,
    *,
    num_draws: int = 30000,
    seed: int = 1234,
    prior_precision: float = 1e-6,
    tau_shape: float = 0.001,
    tau_rate: float = 0.001,
    grid_points: int = 8193,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw exactly from p(coefficients, tau | y) for the Ricker regression.

    The only numerical approximation is the dense 1-D inverse-CDF grid for
    log(tau).  The grid is expanded until both tails are negligible.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if y.ndim != 1 or X.ndim != 2 or X.shape[0] != y.size:
        raise ValueError("Incompatible y and X shapes.")
    if num_draws < 100:
        raise ValueError("num_draws must be at least 100.")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(X)):
        raise ValueError("Posterior sampler received missing or non-finite data.")

    n, p = X.shape
    xtx = X.T @ X
    xty = X.T @ y
    yty = float(y @ y)

    # Eigen coordinates make both the marginal density and conditional draws
    # vectorizable, even though the coefficient covariance depends on tau.
    eigvals, eigvecs = np.linalg.eigh(xtx)
    eigvals = np.maximum(eigvals, 0.0)
    c_eig = eigvecs.T @ xty

    def log_density_log_tau(u: np.ndarray | float) -> np.ndarray:
        u_arr = np.asarray(u, dtype=float)
        tau = np.exp(u_arr)
        den = prior_precision + tau[..., None] * eigvals
        log_det = np.log(den).sum(axis=-1)
        quadratic_gain = ((tau[..., None] * c_eig) ** 2 / den).sum(axis=-1)
        log_p_tau = (
            (tau_shape + n / 2.0 - 1.0) * u_arr
            - tau_rate * tau
            - 0.5 * log_det
            - 0.5 * tau * yty
            + 0.5 * quadratic_gain
        )
        # Jacobian d(tau)/d(log tau) = tau.
        return log_p_tau + u_arr

    opt = scipy_optimize.minimize_scalar(
        lambda value: -float(log_density_log_tau(value)),
        bounds=(-25.0, 25.0),
        method="bounded",
        options={"xatol": 1e-10},
    )
    if not opt.success:
        raise RuntimeError("Could not locate the posterior mode for tau.")

    mode = float(opt.x)
    half_width = 8.0
    for _ in range(10):
        grid = np.linspace(mode - half_width, mode + half_width, grid_points)
        log_w = log_density_log_tau(grid)
        peak = float(np.nanmax(log_w))
        if log_w[0] < peak - 40.0 and log_w[-1] < peak - 40.0:
            break
        half_width *= 1.5
    else:
        warnings.warn("The tau posterior grid retained non-negligible boundary mass.")

    weights = np.exp(log_w - np.nanmax(log_w))
    dx = np.diff(grid)
    trapezoids = 0.5 * (weights[:-1] + weights[1:]) * dx
    cdf = np.concatenate([[0.0], np.cumsum(trapezoids)])
    if not np.isfinite(cdf[-1]) or cdf[-1] <= 0:
        raise RuntimeError("Failed to normalize the posterior density of tau.")
    cdf /= cdf[-1]

    rng = np.random.default_rng(seed)
    log_tau_draws = np.interp(rng.random(num_draws), cdf, grid)
    tau_draws = np.exp(log_tau_draws)

    den = prior_precision + tau_draws[:, None] * eigvals[None, :]
    mean_eig = tau_draws[:, None] * c_eig[None, :] / den
    normal_noise = rng.standard_normal((num_draws, p)) / np.sqrt(den)
    coefficient_draws = (mean_eig + normal_noise) @ eigvecs.T
    return coefficient_draws, tau_draws


def sample_ricker_posterior(
    recruits: np.ndarray,
    spawners: np.ndarray,
    *,
    env: np.ndarray | None = None,
    num_iter: int = 30000,
    num_burnin: int = 0,
    beta_init_reciprocal: bool = False,
    progress: bool = False,
) -> dict[str, np.ndarray]:
    """Sample the same posterior specified by the publication's JAGS model.

    ``num_burnin`` and the two initialization arguments are accepted for API
    compatibility with Dataset S4 but are unnecessary for independent direct
    posterior draws.
    """
    del num_burnin, beta_init_reciprocal, progress
    recruits = np.asarray(recruits, dtype=float)
    spawners = np.asarray(spawners, dtype=float)
    if np.any(recruits <= 0) or np.any(spawners <= 0):
        raise ValueError("Ricker recruits and spawners must be strictly positive.")

    response = np.log(recruits) - np.log(spawners)
    if env is None:
        design = np.column_stack([np.ones(len(spawners)), -spawners])
        seed = _stable_seed_from_arrays(recruits, spawners)
    else:
        env_arr = np.asarray(env, dtype=float)
        design = np.column_stack([np.ones(len(spawners)), -spawners, env_arr])
        seed = _stable_seed_from_arrays(recruits, spawners, env_arr)

    coefficients, tau = _direct_gaussian_regression_posterior(
        response,
        design,
        num_draws=num_iter,
        seed=seed,
    )
    result = {
        "alpha": coefficients[:, 0],
        "beta": coefficients[:, 1],
        "tau_r": tau,
    }
    if env is not None:
        result["g"] = coefficients[:, 2]
    return result


def ricker_return_model_fourfold(
    frame: pd.DataFrame,
    p4: float,
    *,
    env_col: str | None = None,
    num_iter: int = 30000,
    num_burnin: int = 0,
    progress: bool = False,
) -> np.ndarray:
    n = len(frame)
    posterior_recruits: list[np.ndarray | None] = [None] * n
    segments = fourfold_segments(n)
    for fold, pred_idx in enumerate(segments):
        lib_idx = np.concatenate([seg for j, seg in enumerate(segments) if j != fold])
        post = sample_ricker_posterior(
            frame.loc[lib_idx, "recruits"].to_numpy(),
            frame.loc[lib_idx, "spawners"].to_numpy(),
            env=(frame.loc[lib_idx, env_col].to_numpy() if env_col else None),
            num_iter=num_iter,
            num_burnin=num_burnin,
            progress=progress,
        )
        for k in pred_idx:
            exponent = post["alpha"] - post["beta"] * float(frame.loc[k, "spawners"])
            if env_col:
                exponent = exponent + post["g"] * float(frame.loc[k, env_col])
            posterior_recruits[k] = float(frame.loc[k, "spawners"]) * np.exp(exponent)

    returns = np.full(n, np.nan, dtype=float)
    for k in range(1, n):
        current = posterior_recruits[k]
        previous = posterior_recruits[k - 1]
        if current is None or previous is None:
            continue
        returns[k] = float(np.median(current * p4 + previous * (1.0 - p4)))
    return returns


def run_standard_ricker(
    block_data: Mapping[str, pd.DataFrame], paths: Paths,
    *, num_iter: int = 30000, num_burnin: int = 0, progress: bool = False,
    resume: bool = True, force: bool = False,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    final_results = paths.cache_dir / "results_standard_ricker.pkl"
    final_stats = paths.tables_dir / "stats_standard_ricker.csv"
    partial_results = paths.cache_dir / "results_standard_ricker.partial.pkl"
    partial_stats = paths.tables_dir / "stats_standard_ricker.partial.csv"

    if resume and not force and final_results.exists() and final_stats.exists():
        print("Standard Ricker outputs already complete; loading cached results.")
        return load_pickle(final_results), pd.read_csv(final_stats)
    if force:
        for path in (final_results, final_stats, partial_results, partial_stats):
            path.unlink(missing_ok=True)

    if resume and partial_results.exists():
        results: dict[str, pd.DataFrame] = load_pickle(partial_results)
        rows = pd.read_csv(partial_stats).to_dict("records") if partial_stats.exists() else []
    else:
        results, rows = {}, []

    completed = {str(row["stk"]) for row in rows}
    for name, stock_df in block_data.items():
        if name in completed and name in results:
            print(f"Standard Ricker: {name} [cached]")
            continue
        print(f"Standard Ricker: {name}")
        valid = np.isfinite(stock_df["rec45"]) & np.isfinite(stock_df["eff"])
        df = stock_df.loc[valid].reset_index(drop=True)
        p4 = float(np.nanmean(df["rec4"] / df["rec45"]))
        model_frame = pd.DataFrame({
            "years": df["yr"].to_numpy(),
            "spawners": df["eff"].to_numpy(),
            "recruits": df["rec45"].to_numpy(),
        })
        pred = ricker_return_model_fourfold(
            model_frame, p4, num_iter=num_iter, num_burnin=num_burnin, progress=progress,
        )
        out = pd.DataFrame({"year": df["yr"].to_numpy(), "obs": df["ret"].to_numpy(), "pred": pred})
        results[name] = out
        rows = [row for row in rows if str(row["stk"]) != name]
        rows.append({**compute_stats(out["obs"], out["pred"]), "stk": name,
                     "columns": "eff", "E": 1})
        save_pickle(results, partial_results)
        pd.DataFrame(rows).to_csv(partial_stats, index=False)

    stats_df = pd.DataFrame(rows)
    save_pickle(results, final_results)
    stats_df.to_csv(final_stats, index=False)
    partial_results.unlink(missing_ok=True)
    partial_stats.unlink(missing_ok=True)
    return results, stats_df


def run_extended_ricker(
    block_data: Mapping[str, pd.DataFrame], paths: Paths,
    *, num_iter: int = 30000, num_burnin: int = 0, progress: bool = False,
    resume: bool = True, force: bool = False,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    final_results = paths.cache_dir / "results_extended_ricker.pkl"
    final_stats = paths.tables_dir / "stats_extended_ricker.csv"
    partial_results = paths.cache_dir / "results_extended_ricker.partial.pkl"
    partial_stats = paths.tables_dir / "stats_extended_ricker.partial.csv"

    if resume and not force and final_results.exists() and final_stats.exists():
        print("Extended Ricker outputs already complete; loading cached results.")
        return load_pickle(final_results), pd.read_csv(final_stats)
    if force:
        for path in (final_results, final_stats, partial_results, partial_stats):
            path.unlink(missing_ok=True)

    if resume and partial_results.exists():
        results: dict[str, pd.DataFrame] = load_pickle(partial_results)
        stat_rows = pd.read_csv(partial_stats).to_dict("records") if partial_stats.exists() else []
        print(f"Resuming after {len(stat_rows)} completed stock-environment fits.")
    else:
        results, stat_rows = {}, []

    completed_pairs = {(str(row["stk"]), str(row["columns"])) for row in stat_rows}
    for name, stock_df in block_data.items():
        print(f"Extended Ricker: {name}")
        valid = np.isfinite(stock_df["rec45"]) & np.isfinite(stock_df["eff"])
        df = stock_df.loc[valid].reset_index(drop=True)
        p4 = float(np.nanmean(df["rec4"] / df["rec45"]))
        output = results.get(name)
        if output is None:
            output = pd.DataFrame({"year": df["yr"].to_numpy(), "obs": df["ret"].to_numpy()})

        for env_name in ENV_NAMES:
            label = f"eff, {env_name}"
            if (name, label) in completed_pairs and label in output.columns:
                print(f"  {env_name} [cached]")
                continue
            print(f"  {env_name}")
            model_frame = pd.DataFrame({
                "years": df["yr"].to_numpy(),
                "spawners": df["eff"].to_numpy(),
                "recruits": df["rec45"].to_numpy(),
                "env": df[env_name].to_numpy(),
            })
            pred = ricker_return_model_fourfold(
                model_frame, p4, env_col="env", num_iter=num_iter,
                num_burnin=num_burnin, progress=progress,
            )
            output[label] = pred
            stat_rows = [row for row in stat_rows
                         if not (str(row["stk"]) == name and str(row["columns"]) == label)]
            stat_rows.append({**compute_stats(output["obs"], pred), "columns": label,
                              "stk": name, "E": 2})
            completed_pairs.add((name, label))
            results[name] = output
            save_pickle(results, partial_results)
            pd.DataFrame(stat_rows).to_csv(partial_stats, index=False)
        results[name] = output

    stats_df = pd.DataFrame(stat_rows)
    save_pickle(results, final_results)
    stats_df.to_csv(final_stats, index=False)
    partial_results.unlink(missing_ok=True)
    partial_stats.unlink(missing_ok=True)
    return results, stats_df

# ---------------------------------------------------------------------------
# Combine best models and statistical comparisons
# ---------------------------------------------------------------------------

def combine_best_models(paths: Paths) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    simple_results = load_pickle(paths.cache_dir / "results_univariate_EDM.pkl")
    simple_stats = pd.read_csv(paths.tables_dir / "stats_univariate_EDM.csv")
    multi_results = load_pickle(paths.cache_dir / "results_multivariate_EDM.pkl")
    multi_stats_dict = load_pickle(paths.cache_dir / "stats_multivariate_EDM.pkl")
    standard_results = load_pickle(paths.cache_dir / "results_standard_ricker.pkl")
    standard_stats = pd.read_csv(paths.tables_dir / "stats_standard_ricker.csv")
    extended_results = load_pickle(paths.cache_dir / "results_extended_ricker.pkl")
    extended_stats = pd.read_csv(paths.tables_dir / "stats_extended_ricker.csv")

    predictions: dict[str, pd.DataFrame] = {}
    stat_records = []
    for stock in standard_results:
        ricker_rows = extended_stats.loc[extended_stats["stk"] == stock]
        best_ricker = str(ricker_rows.loc[ricker_rows["rho"].idxmax(), "columns"])
        edm_rows = multi_stats_dict[stock]
        best_edm = str(edm_rows.loc[edm_rows["rho"].idxmax(), "columns"])

        predictions[stock] = pd.DataFrame({
            "year": standard_results[stock]["year"],
            "obs": standard_results[stock]["obs"],
            "ricker_univar_pred": standard_results[stock]["pred"],
            "simplex_univar_pred": simple_results[stock]["pred"],
            "ricker_multivar_pred": extended_results[stock][best_ricker],
            "simplex_multivar_pred": multi_results[stock][best_edm],
        })

        s_ricker = standard_stats.loc[standard_stats["stk"] == stock].iloc[0].to_dict()
        s_ricker.update({"data": "univariate", "model": "Ricker", "columns": "eff", "E": 1})
        s_edm = simple_stats.loc[simple_stats["stk"] == stock].iloc[0].to_dict()
        s_edm.update({"data": "univariate", "model": "EDM", "columns": "eff", "E": 1})
        m_ricker = ricker_rows.loc[ricker_rows["rho"].idxmax()].to_dict()
        m_ricker.update({"data": "multivariate", "model": "Ricker"})
        m_edm = edm_rows.loc[edm_rows["rho"].idxmax()].to_dict()
        m_edm.update({"data": "multivariate", "model": "EDM"})
        stat_records.extend([s_ricker, s_edm, m_ricker, m_edm])

    stats_df = pd.DataFrame(stat_records)
    save_pickle(predictions, paths.cache_dir / "preds_combined.pkl")
    stats_df.to_csv(paths.tables_dir / "stats_combined.csv", index=False)
    return predictions, stats_df


def _olshc4_slope_se(x: np.ndarray, y: np.ndarray) -> float:
    valid = np.isfinite(x) & np.isfinite(y)
    x = np.asarray(x[valid], dtype=float)
    y = np.asarray(y[valid], dtype=float)
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    residuals = y - X @ beta
    xtx_inv = np.linalg.inv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    d = np.minimum(4.0, (n * h) / np.sum(h))
    scale = residuals ** 2 / np.power(1.0 - h, d)
    hc4 = xtx_inv @ X.T @ np.diag(scale) @ X @ xtx_inv
    return float(np.sqrt(hc4[1, 1]))


def _pcorhc4_err(x: np.ndarray, y: np.ndarray) -> float:
    xz = (x - np.mean(x)) / np.std(x, ddof=1)
    yz = (y - np.mean(y)) / np.std(y, ddof=1)
    return _olshc4_slope_se(xz, yz)


def rho_comp(x1: np.ndarray, x2: np.ndarray, y: np.ndarray) -> dict[str, float]:
    valid = np.isfinite(x1) & np.isfinite(x2) & np.isfinite(y)
    x1 = np.asarray(x1[valid], dtype=float)
    x2 = np.asarray(x2[valid], dtype=float)
    y = np.asarray(y[valid], dtype=float)
    n = len(y)
    r12 = float(np.corrcoef(x1, y)[0, 1])
    r13 = float(np.corrcoef(x2, y)[0, 1])
    r23 = float(np.corrcoef(x1, x2)[0, 1])
    err12 = _pcorhc4_err(x1, y)
    err13 = _pcorhc4_err(x2, y)
    numerator = (r23 - 0.5 * r12 * r13) * (1 - r12**2 - r13**2 - r23**2) + r23**3
    denominator = (1 - r12**2) * (1 - r13**2)
    corhat = numerator / denominator
    correction = 2 * corhat * err12 * err13
    err_diff = math.sqrt(max(0.0, err12**2 + err13**2 - correction))
    statistic = (r12 - r13) / err_diff
    df = n - 2
    p = float(1.0 - scipy_stats.t.cdf(statistic, df=df))
    return {"df": float(df), "statistic": float(statistic), "p_value": p}


def comparison_tests(paths: Paths, *, legacy_normalization: bool = True) -> pd.DataFrame:
    preds = load_pickle(paths.cache_dir / "preds_combined.pkl")
    frames = []
    for stock, frame in preds.items():
        df = frame.copy()
        sigma = float(np.nanstd(df["obs"], ddof=1))
        mu = float(np.nanmean(df["obs"]))
        cols = ["obs", "simplex_univar_pred", "ricker_univar_pred",
                "simplex_multivar_pred", "ricker_multivar_pred"]
        if legacy_normalization:
            # This exactly follows Dataset S4 lines 1742-1748, even though the
            # paper describes ordinary z-score normalization.
            for col in cols:
                df[col] = (df[col] - sigma) / mu
        else:
            for col in cols:
                df[col] = (df[col] - mu) / sigma
        df["stk"] = stock
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)

    comparisons = [
        ("simple EDM vs. Ricker", "simplex_univar_pred", "ricker_univar_pred"),
        ("multivariate EDM vs. extended Ricker", "simplex_multivar_pred", "ricker_multivar_pred"),
        ("extended Ricker vs. Ricker", "ricker_multivar_pred", "ricker_univar_pred"),
        ("multivariate EDM vs. simple EDM", "simplex_multivar_pred", "simplex_univar_pred"),
    ]
    rows = []
    for name, x1_col, x2_col in comparisons:
        valid = np.isfinite(combined[x1_col]) & np.isfinite(combined[x2_col]) & np.isfinite(combined["obs"])
        x1 = combined.loc[valid, x1_col].to_numpy()
        x2 = combined.loc[valid, x2_col].to_numpy()
        y = combined.loc[valid, "obs"].to_numpy()
        errors1 = np.abs(y - x1)
        errors2 = np.abs(y - x2)
        mae_test = scipy_stats.ttest_rel(errors1, errors2, alternative="less")
        rho_test = rho_comp(x1, x2, y)
        rows.extend([
            {"comparison": name, "performance_measure": "rho", "test_type": "t",
             "test_statistic": rho_test["statistic"], "df": rho_test["df"],
             "p_value": rho_test["p_value"]},
            {"comparison": name, "performance_measure": "MAE", "test_type": "paired t",
             "test_statistic": float(mae_test.statistic), "df": float(len(y) - 1),
             "p_value": float(mae_test.pvalue)},
        ])
    result = pd.DataFrame(rows)
    suffix = "legacy" if legacy_normalization else "zscore"
    result.to_csv(paths.tables_dir / f"Table_S2_comparisons_{suffix}.csv", index=False)
    return result


# ---------------------------------------------------------------------------
# CCM-style diagnostic and supplemental analyses
# ---------------------------------------------------------------------------

def leave_one_out_block_simplex(block: pd.DataFrame, target: str, columns: Sequence[str]) -> np.ndarray:
    X = block[list(columns)].to_numpy(dtype=float)
    y = block[target].to_numpy(dtype=float)
    idx = np.arange(len(block), dtype=int)
    pred, _ = simplex_project(X, y, idx, idx, len(columns) + 1,
                              time_indices=idx, exclusion_radius=0)
    return pred


def compute_ccm(block_data: Mapping[str, pd.DataFrame], paths: Paths) -> pd.DataFrame:
    rows = []
    for name, stock_df in block_data.items():
        valid = np.isfinite(stock_df["rec45"]) & np.isfinite(stock_df["eff"])
        block = stock_df.loc[valid].reset_index(drop=True)
        row: dict[str, Any] = {"stock": name, "N": int(valid.sum())}
        for env in ENV_NAMES:
            pred = leave_one_out_block_simplex(block, env, ["rec45_n", "eff_n"])
            row[env] = compute_stats(block[env], pred)["rho"]
        rows.append(row)
    out = pd.DataFrame(rows).set_index("stock")
    out.insert(1, "95% p", np.tanh(scipy_stats.norm.ppf(0.95, scale=1 / np.sqrt(out["N"] - 3))))
    out.to_csv(paths.tables_dir / "Table_S3_CCM.csv")
    return out


def compute_chilko_smolt_forecasts(block_data: Mapping[str, pd.DataFrame], paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    stock_df = block_data["Chilko"].copy()
    if "juv" not in stock_df.columns:
        raise ValueError("sockeye_data.csv does not contain the 'juv' column required for Figure S4.")
    stock_df["juv_n"] = normalize_by_cycle_line(stock_df["juv"])["ts"].to_numpy()
    valid = np.isfinite(stock_df["rec45"]) & np.isfinite(stock_df["eff"])
    df = stock_df.loc[valid].reset_index(drop=True)
    env = normalize_frame(stock_df[ENV_NAMES]).loc[valid].reset_index(drop=True)
    block = pd.DataFrame({
        "years": df["yr"], "eff": df["eff_n"], "juv": df["juv_n"],
        "rec4": df["rec4_n"], "rec5": df["rec5_n"],
    })
    block = pd.concat([block, env], axis=1)

    candidates = [("eff", "juv", *combo) for size in (1, 2)
                  for combo in itertools.combinations(ENV_NAMES, size)]
    candidates.append(("eff", "juv"))
    output = pd.DataFrame({"year": df["yr"], "obs": df["ret"]})
    rows = []
    for cols in candidates:
        rec4_n, _ = block_simplex_fourfold(block, "rec4", cols)
        rec5_n, _ = block_simplex_fourfold(block, "rec5", cols)
        rec4 = rec4_n * df["rec4_sigma"].to_numpy() + df["rec4_mu"].to_numpy()
        rec5 = rec5_n * df["rec5_sigma"].to_numpy() + df["rec5_mu"].to_numpy()
        forecast = rec4 + np.concatenate([[np.nan], rec5[:-1]])
        label = ", ".join(cols)
        output[label] = forecast
        rows.append({**compute_stats(output["obs"], forecast), "columns": label})
    stats_df = pd.DataFrame(rows)
    output.to_csv(paths.cache_dir / "results_chilko_smolts.csv", index=False)
    stats_df.to_csv(paths.tables_dir / "stats_chilko_smolts.csv", index=False)
    return output, stats_df


def late_shuswap_predictions_with_variance(block_data: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    stock_df = block_data["Late Shuswap"]
    valid = np.isfinite(stock_df["rec45"]) & np.isfinite(stock_df["eff"])
    df = stock_df.loc[valid].reset_index(drop=True)
    env = normalize_frame(stock_df[ENV_NAMES]).loc[valid].reset_index(drop=True)
    block = pd.DataFrame({
        "years": df["yr"], "eff": df["eff_n"],
        "rec4": df["rec4_n"], "rec5": df["rec5_n"],
    })
    block = pd.concat([block, env], axis=1)
    columns = ["eff", "D_may", "PT_jul"]
    rec4_n, var4_n = block_simplex_fourfold(block, "rec4", columns)
    rec5_n, var5_n = block_simplex_fourfold(block, "rec5", columns)
    rec4 = rec4_n * df["rec4_sigma"].to_numpy() + df["rec4_mu"].to_numpy()
    rec5 = rec5_n * df["rec5_sigma"].to_numpy() + df["rec5_mu"].to_numpy()
    var4 = var4_n * df["rec4_sigma"].to_numpy() ** 2
    var5 = var5_n * df["rec5_sigma"].to_numpy() ** 2
    pred = rec4 + np.concatenate([[np.nan], rec5[:-1]])
    pred_var = var4 + np.concatenate([[np.nan], var5[:-1]])
    return pd.DataFrame({
        "year": df["yr"].to_numpy() + 4,
        "obs": df["ret"].to_numpy(),
        "pred": pred,
        "pred_var": pred_var,
        "pred_std_err": np.sqrt(pred_var),
    })


# ---------------------------------------------------------------------------
# Figures and result tables
# ---------------------------------------------------------------------------


def _save_figure(fig: Any, figures_dir: Path, stem: str) -> None:
    """Save each figure as both PDF and PNG.

    PDF files preserve the publication-style vector output, while PNG files are
    embedded directly in the executed result notebook.
    """
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / f"{stem}.pdf")
    fig.savefig(figures_dir / f"{stem}.png", dpi=180, bbox_inches="tight")


def compute_seymour_ricker_posteriors(
    block_data: Mapping[str, pd.DataFrame], paths: Paths,
    *, num_iter: int, num_burnin: int,
) -> dict[str, dict[str, np.ndarray]]:
    df = block_data["Seymour"]
    valid = np.isfinite(df["rec"]) & np.isfinite(df["eff"])
    recruits = df.loc[valid, "rec"].to_numpy()
    spawners = df.loc[valid, "eff"].to_numpy()
    half = len(recruits) // 2
    result = {
        "first_half": sample_ricker_posterior(recruits[:half], spawners[:half], num_iter=num_iter,
                                               num_burnin=num_burnin, beta_init_reciprocal=False),
        "second_half": sample_ricker_posterior(recruits[half:], spawners[half:], num_iter=num_iter,
                                                num_burnin=num_burnin, beta_init_reciprocal=False),
        "all": sample_ricker_posterior(recruits, spawners, num_iter=num_iter,
                                       num_burnin=num_burnin, beta_init_reciprocal=False),
    }
    save_pickle(result, paths.cache_dir / "params_ricker_seymour.pkl")
    return result


def plot_figure_1a(block_data: Mapping[str, pd.DataFrame], paths: Paths,
                    posteriors: Mapping[str, Mapping[str, np.ndarray]]) -> None:
    df = block_data["Seymour"]
    valid = np.isfinite(df["rec"]) & np.isfinite(df["eff"])
    years = df.loc[valid, "yr"].to_numpy()
    recruits = df.loc[valid, "rec"].to_numpy()
    spawners = df.loc[valid, "eff"].to_numpy()
    half = len(recruits) // 2
    grid = np.linspace(np.min(spawners), np.max(spawners), 300)

    def curve(post: Mapping[str, np.ndarray]) -> np.ndarray:
        return np.array([np.median(s * np.exp(post["alpha"] - post["beta"] * s)) for s in grid])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(spawners[:half], recruits[:half], marker="^", facecolors="none", label=f"{years[0]}–{years[half-1]}")
    ax.scatter(spawners[half:], recruits[half:], marker="v", facecolors="none", label=f"{years[half]}–{years[-1]}")
    ax.plot(grid, curve(posteriors["first_half"]), label="first half")
    ax.plot(grid, curve(posteriors["second_half"]), label="second half")
    ax.plot(grid, curve(posteriors["all"]), label="all years")
    ax.set_xlabel("Spawners (millions of fish)")
    ax.set_ylabel("Recruits (millions of fish)")
    ax.legend()
    fig.tight_layout()
    _save_figure(fig, paths.figures_dir, "Figure_1A_Seymour_Ricker_halves")
    plt.close(fig)


def _seymour_environment_data(block_data: Mapping[str, pd.DataFrame]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = block_data["Seymour"]
    valid = np.isfinite(df["rec45"]) & np.isfinite(df["eff"])
    return (df.loc[valid, "eff"].to_numpy(), df.loc[valid, "PT_apr"].to_numpy(),
            df.loc[valid, "rec45"].to_numpy())


def plot_figure_1bc(
    block_data: Mapping[str, pd.DataFrame], paths: Paths,
    *, num_iter: int, num_burnin: int,
) -> None:
    spawners, env, recruits = _seymour_environment_data(block_data)
    params = sample_ricker_posterior(recruits, spawners, env=env, num_iter=num_iter,
                                     num_burnin=num_burnin, beta_init_reciprocal=True)
    x = np.linspace(np.min(spawners), np.max(spawners), 16)
    y = np.linspace(np.min(env), np.max(env), 16)
    Xg, Yg = np.meshgrid(x, y, indexing="ij")
    Zr = np.empty_like(Xg)
    for i in range(Xg.shape[0]):
        for j in range(Xg.shape[1]):
            S, E = Xg[i, j], Yg[i, j]
            Zr[i, j] = np.median(S * np.exp(params["alpha"] - params["beta"] * S + params["g"] * E))

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(spawners, env, recruits, s=15)
    ax.plot_wireframe(Xg, Yg, Zr)
    ax.set_xlabel("Spawners")
    ax.set_ylabel("Pine Island April SST (standardized)")
    ax.set_zlabel("Recruits")
    fig.tight_layout()
    _save_figure(fig, paths.figures_dir, "Figure_1B_extended_Ricker_surface")
    plt.close(fig)

    # Historical EDM surface: train on observed states and predict the grid with E+1=3 neighbors.
    sx = (spawners - np.mean(spawners)) / np.std(spawners, ddof=1)
    ey = (env - np.mean(env)) / np.std(env, ddof=1)
    grid_states = np.column_stack([
        ((Xg.ravel() - np.mean(spawners)) / np.std(spawners, ddof=1)),
        ((Yg.ravel() - np.mean(env)) / np.std(env, ddof=1)),
    ])
    observed_states = np.column_stack([sx, ey])
    all_states = np.vstack([observed_states, grid_states])
    targets = np.concatenate([recruits, np.full(len(grid_states), np.nan)])
    lib = np.arange(len(observed_states))
    pred = np.arange(len(observed_states), len(all_states))
    grid_pred, _ = simplex_project(all_states, targets, lib, pred, 3)
    Ze = grid_pred[pred].reshape(Xg.shape)

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(spawners, env, recruits, s=15)
    ax.plot_wireframe(Xg, Yg, Ze)
    ax.set_xlabel("Spawners")
    ax.set_ylabel("Pine Island April SST (standardized)")
    ax.set_zlabel("Recruits")
    fig.tight_layout()
    _save_figure(fig, paths.figures_dir, "Figure_1C_EDM_surface")
    plt.close(fig)


def plot_figure_2(paths: Paths) -> None:
    df = pd.read_csv(paths.data_dir / "sockeye_ret_data.csv")
    require_columns(df, ["yr", "ret"], "sockeye_ret_data.csv")
    cycle = df["yr"].astype(int) % 4
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(df["yr"], df["ret"], edgecolor="black", facecolor="white")
    for bar, cyc in zip(bars, cycle):
        if cyc == (1954 % 4):
            bar.set_facecolor("black")
    ax.set_xlabel("Year")
    ax.set_ylabel("Returns (millions of fish)")
    fig.tight_layout()
    _save_figure(fig, paths.figures_dir, "Figure_2_total_returns")
    plt.close(fig)


def plot_figure_4(paths: Paths) -> None:
    stats_df = pd.read_csv(paths.tables_dir / "stats_combined.csv")
    stocks = STOCK_ORDER
    models = [
        ("Ricker", "univariate", "Ricker"),
        ("Ricker", "multivariate", "extended Ricker"),
        ("EDM", "univariate", "simple EDM"),
        ("EDM", "multivariate", "multivariate EDM"),
    ]
    x = np.arange(len(stocks))
    width = 0.2
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (model, data, label) in enumerate(models):
        vals = []
        for stock in stocks:
            row = stats_df.loc[(stats_df["stk"] == stock) & (stats_df["model"] == model) & (stats_df["data"] == data)]
            vals.append(float(row["rho"].iloc[0]))
        ax.bar(x + (i - 1.5) * width, vals, width=width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(stocks, rotation=60, ha="right")
    ax.set_ylabel(r"Forecast accuracy ($\rho$)")
    ax.legend()
    fig.tight_layout()
    _save_figure(fig, paths.figures_dir, "Figure_4_forecast_accuracy")
    plt.close(fig)


def plot_nonlinearity(paths: Paths) -> None:
    result = load_pickle(paths.cache_dir / "results_nonlinearity_aggregated.pkl")
    simplex = result["simplex"]
    smap = result["smap"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    axes[0].plot(simplex["E"], np.maximum(0, simplex["rho"]))
    axes[0].set_xlabel("E")
    axes[0].set_ylabel(r"$\rho$")
    axes[1].plot(smap["theta"], 1 - smap["mae"])
    axes[1].set_xlim(0, 4)
    axes[1].set_xlabel(r"$\theta$")
    axes[1].set_ylabel("1 - MAE")
    fig.tight_layout()
    _save_figure(fig, paths.figures_dir, "Figure_S2_nonlinearity")
    plt.close(fig)


def plot_mae_comparison(paths: Paths) -> None:
    stats_df = pd.read_csv(paths.tables_dir / "stats_combined.csv")
    stocks = STOCK_ORDER
    models = [
        ("Ricker", "univariate", "Ricker"),
        ("Ricker", "multivariate", "extended Ricker"),
        ("EDM", "univariate", "simple EDM"),
        ("EDM", "multivariate", "multivariate EDM"),
    ]
    x = np.arange(len(stocks))
    width = 0.2
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (model, data, label) in enumerate(models):
        vals = []
        for stock in stocks:
            row = stats_df.loc[(stats_df["stk"] == stock) & (stats_df["model"] == model) & (stats_df["data"] == data)]
            vals.append(float(row["mae"].iloc[0]))
        ax.bar(x + (i - 1.5) * width, vals, width=width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(stocks, rotation=60, ha="right")
    ax.set_ylabel("Forecast error (MAE)")
    ax.legend()
    fig.tight_layout()
    _save_figure(fig, paths.figures_dir, "Figure_S3_MAE")
    plt.close(fig)


def plot_chilko_smolt_model(paths: Paths) -> None:
    simple = pd.read_csv(paths.tables_dir / "stats_univariate_EDM.csv")
    multi = pd.read_csv(paths.tables_dir / "stats_multivariate_EDM.csv")
    smolt = pd.read_csv(paths.tables_dir / "stats_chilko_smolts.csv")
    s1 = simple.loc[simple["stk"] == "Chilko"].iloc[0]
    s2 = multi.loc[multi["stk"] == "Chilko"].sort_values("rho", ascending=False).iloc[0]
    s3 = smolt.sort_values("rho", ascending=False).iloc[0]
    labels = ["spawners", "+ environment", "+ environment & smolts"]
    rho = [s1["rho"], s2["rho"], s3["rho"]]
    mae = [s1["mae"], s2["mae"], s3["mae"]]
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].bar(labels, rho, edgecolor="black")
    axes[0].set_ylabel("Forecast accuracy (rho)")
    axes[1].bar(labels, mae, edgecolor="black")
    axes[1].set_ylabel("Forecast error (MAE)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=70)
    fig.tight_layout()
    _save_figure(fig, paths.figures_dir, "Figure_S4_Chilko_smolts")
    plt.close(fig)


def plot_late_shuswap_ci(block_data: Mapping[str, pd.DataFrame], paths: Paths) -> None:
    df = late_shuswap_predictions_with_variance(block_data)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(df["year"], df["obs"], label="Observed")
    ax.errorbar(df["year"], df["pred"], yerr=df["pred_std_err"], fmt="o", label="Predicted (±1 SE)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Returns (millions of fish)")
    ax.legend()
    fig.tight_layout()
    _save_figure(fig, paths.figures_dir, "Figure_S5_Late_Shuswap_CI")
    plt.close(fig)


def create_table_1(paths: Paths) -> pd.DataFrame:
    stats_df = pd.read_csv(paths.tables_dir / "stats_combined.csv")
    rows = []
    for stock in STOCK_ORDER:
        for model in ("Ricker", "EDM"):
            row = stats_df.loc[(stats_df["stk"] == stock) & (stats_df["model"] == model) & (stats_df["data"] == "multivariate")].iloc[0]
            predictors = str(row["columns"]).replace("eff", "S")
            rows.append({"Stock": stock, "Model": model, "Predictors": predictors,
                         "No. predictions": int(row["N"]), "rho": row["rho"], "MAE": row["mae"]})
    table = pd.DataFrame(rows)
    table.to_csv(paths.tables_dir / "Table_1.csv", index=False)
    table.to_html(paths.tables_dir / "Table_1.html", index=False, float_format=lambda x: f"{x:.3f}")
    return table


def create_table_s4(paths: Paths) -> pd.DataFrame:
    stats = pd.read_csv(paths.tables_dir / "stats_multivariate_EDM.csv")
    out = stats[["stk", "columns", "N", "rho", "mae"]].rename(columns={
        "stk": "stock", "columns": "predictors", "N": "num_predictions", "mae": "MAE"
    })
    out.to_csv(paths.tables_dir / "Table_S4_all_EDM_models.csv", index=False)
    return out


def validate_against_publication(paths: Paths, rho_tolerance: float = 0.04,
                                 mae_abs_tolerance: float = 0.08,
                                 mae_rel_tolerance: float = 0.08) -> pd.DataFrame:
    reproduced = create_table_1(paths).rename(columns={
        "Stock": "stock", "Model": "model", "Predictors": "predictors",
        "No. predictions": "N", "MAE": "MAE",
    })
    merged = PUBLISHED_TABLE_1.merge(reproduced, on=["stock", "model"], suffixes=("_published", "_python"))
    merged["rho_difference"] = merged["rho_python"] - merged["rho_published"]
    merged["MAE_difference"] = merged["MAE_python"] - merged["MAE_published"]
    merged["N_match"] = merged["N_python"] == merged["N_published"]
    merged["rho_close"] = np.abs(merged["rho_difference"]) <= rho_tolerance
    mae_tol = np.maximum(mae_abs_tolerance, mae_rel_tolerance * np.abs(merged["MAE_published"]))
    merged["MAE_close"] = np.abs(merged["MAE_difference"]) <= mae_tol
    merged["pass"] = merged["N_match"] & merged["rho_close"] & merged["MAE_close"]
    merged.to_csv(paths.output_dir / "validation_against_published_Table_1.csv", index=False)
    return merged


def write_environment_record(paths: Paths, args: argparse.Namespace) -> None:
    record = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy_stats.__version__ if hasattr(scipy_stats, "__version__") else "see scipy package",
        "arguments": vars(args),
    }
    try:
        import scipy
        record["scipy"] = scipy.__version__
    except Exception:
        pass
    try:
        record["ricker_sampler"] = "direct NumPy/SciPy posterior sampler"
    except Exception:
        record["ricker_sampler"] = "direct sampler"
    (paths.output_dir / "environment.json").write_text(json.dumps(record, indent=2, default=str))


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------

def preflight(paths: Paths, *, check_sampler: bool = True, **_: Any) -> None:
    files = check_inputs(paths)
    print("Input files:")
    for key, path in files.items():
        print(f"  {key:12s} {path.name} ({path.stat().st_size:,} bytes)")
    stock = pd.read_csv(files["stock"])
    env = pd.read_csv(files["environment"])
    returns = pd.read_csv(files["returns"])
    require_columns(stock, ["stk", "yr", "eff", "rec4", "rec5"], files["stock"].name)
    require_columns(env, ["year", *ENV_NAMES], files["environment"].name)
    require_columns(returns, ["yr", "ret"], files["returns"].name)
    print(f"Stocks: {stock['stk'].nunique()} | stock rows: {len(stock)} | environment rows: {len(env)}")
    if check_sampler:
        test = sample_ricker_posterior(
            recruits=np.array([2.0, 3.5, 4.0, 5.5]),
            spawners=np.array([1.0, 1.5, 2.0, 2.5]),
            num_iter=500,
        )
        if not np.all(np.isfinite(test["alpha"])):
            raise RuntimeError("Direct Ricker posterior self-test failed.")
        print("Direct Bayesian Ricker sampler self-test: OK")
    print("Preflight: OK")

# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def load_or_preprocess(paths: Paths, force: bool = False) -> dict[str, pd.DataFrame]:
    cache = paths.cache_dir / "block_data.pkl"
    if cache.exists() and not force:
        return load_pickle(cache)
    return preprocess_data(paths)


def run_pipeline(args: argparse.Namespace) -> None:
    paths = Paths.create(args.project_dir, args.data_dir, args.output_dir)
    write_environment_record(paths, args)
    if args.stage == "preflight":
        preflight(paths, check_jags=True)
        return
    block_data = load_or_preprocess(paths, force=args.force_preprocess)

    if args.stage in {"preprocess"}:
        print("Preprocessing complete.")
        return

    if args.stage in {"all", "nonlinearity"}:
        compute_nonlinearity_aggregated(block_data, paths)
        test_nonlinearity_aggregated(block_data, paths, num_shuffles=args.shuffles, seed=args.seed)
        compute_nonlinearity_stock(block_data, paths, num_shuffles=args.shuffles, seed=args.seed)
        plot_nonlinearity(paths)
        if args.stage == "nonlinearity":
            return

    if args.stage in {"all", "edm"}:
        run_simple_edm(block_data, paths)
        run_multivariate_edm(block_data, paths)
        if args.stage == "edm":
            return

    if args.stage in {"all", "ricker"}:
        run_standard_ricker(block_data, paths, num_iter=args.iterations,
                            num_burnin=args.burnin, progress=args.jags_progress)
        run_extended_ricker(block_data, paths, num_iter=args.iterations,
                            num_burnin=args.burnin, progress=args.jags_progress)
        if args.stage == "ricker":
            return

    if args.stage in {"all", "combine"}:
        combine_best_models(paths)
        comparison_tests(paths, legacy_normalization=True)
        comparison_tests(paths, legacy_normalization=False)
        create_table_1(paths)
        create_table_s4(paths)
        compute_ccm(block_data, paths)
        plot_figure_4(paths)
        plot_mae_comparison(paths)
        if args.stage == "combine":
            return

    if args.stage in {"all", "figures"}:
        plot_figure_2(paths)
        posteriors = compute_seymour_ricker_posteriors(
            block_data, paths, num_iter=args.iterations, num_burnin=args.burnin,
        )
        plot_figure_1a(block_data, paths, posteriors)
        plot_figure_1bc(block_data, paths, num_iter=args.iterations, num_burnin=args.burnin)
        try:
            compute_chilko_smolt_forecasts(block_data, paths)
            plot_chilko_smolt_model(paths)
        except ValueError as exc:
            warnings.warn(str(exc))
        plot_late_shuswap_ci(block_data, paths)
        if args.stage == "figures":
            return

    if args.stage in {"all", "validate"}:
        validation = validate_against_publication(paths)
        passed = int(validation["pass"].sum())
        print(f"Validation: {passed}/{len(validation)} Table 1 rows within configured tolerance.")
        if args.stage == "validate":
            return


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reproduce Ye et al. (2015) PNAS in Python.")
    parser.add_argument("--project-dir", default=".", help="Project root directory.")
    parser.add_argument("--data-dir", default=None, help="Directory containing the three CSV files.")
    parser.add_argument("--output-dir", default=None, help="Output directory; default PROJECT/outputs.")
    parser.add_argument("--stage", choices=[
        "preflight", "preprocess", "nonlinearity", "edm", "ricker", "combine", "figures", "validate", "all"
    ], default="all")
    parser.add_argument("--iterations", type=int, default=30000,
                        help="Independent posterior draws for each Ricker fit (default: 30000).")
    parser.add_argument("--burnin", type=int, default=20000,
                        help="Accepted for compatibility; direct sampler needs no burn-in.")
    parser.add_argument("--shuffles", type=int, default=500,
                        help="Permutation replicates for nonlinearity tests (paper: 500).")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--force-preprocess", action="store_true")
    parser.add_argument("--jags-progress", action="store_true")
    parser.add_argument("--quick", action="store_true",
                        help="Smoke-test settings: 1000 draws, 500 burn-in, 20 shuffles.")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.quick:
        args.iterations = 1000
        args.burnin = 500
        args.shuffles = 20
        print("QUICK MODE: results are only an installation test, not a publication reproduction.")
    start = time.time()
    run_pipeline(args)
    print(f"Finished in {(time.time() - start) / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
