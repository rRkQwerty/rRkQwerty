"""
Запуск:
    pip install streamlit pandas numpy matplotlib
    streamlit run anomaly_detector_changed.py
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

@dataclass
class TrafficConfig:
    n_points: int = 1440          
    base_bytes: float = 50_000.0 
    base_packets: float = 80.0    
    base_conns: float = 12.0    
    daily_amp: float = 0.6      
    noise_sigma: float = 0.08   
    anomaly_rate: float = 0.02   
    seed: int = 42


def generate_traffic(cfg: TrafficConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    t = np.arange(cfg.n_points)
    daily = 1.0 + cfg.daily_amp * np.sin(2 * math.pi * t / cfg.n_points - math.pi / 2)
    noise = rng.normal(1.0, cfg.noise_sigma, cfg.n_points)

    bytes_per_s = cfg.base_bytes * daily * noise
    packets_per_s = cfg.base_packets * daily * (1 + rng.normal(0, cfg.noise_sigma, cfg.n_points))
    conns_per_s = cfg.base_conns * daily * (1 + rng.normal(0, cfg.noise_sigma, cfg.n_points))

    n_anom = int(cfg.n_points * cfg.anomaly_rate)
    labels = np.zeros(cfg.n_points, dtype=int)
    anom_idx = rng.choice(cfg.n_points, size=n_anom, replace=False)
    for i in anom_idx:
        kind = rng.integers(0, 3)
        if kind == 0:                 
            bytes_per_s[i] *= rng.uniform(8, 15)
            packets_per_s[i] *= rng.uniform(8, 15)
        elif kind == 1:                
            conns_per_s[i] *= rng.uniform(10, 25)
            packets_per_s[i] *= rng.uniform(2, 4)
        else:                           
            span = rng.integers(3, 8)
            end = min(cfg.n_points, i + span)
            bytes_per_s[i:end] *= rng.uniform(3, 6)
            labels[i:end] = 1
        labels[i] = 1

    times = pd.date_range("2026-01-01", periods=cfg.n_points, freq="min")
    return pd.DataFrame({
        "timestamp": times,
        "bytes_per_s": np.maximum(bytes_per_s, 0).round(0),
        "packets_per_s": np.maximum(packets_per_s, 0).round(0),
        "conns_per_s": np.maximum(conns_per_s, 0).round(0),
        "is_anomaly_true": labels,
    })

def zscore_detect(values: np.ndarray, threshold: float = 3.0) -> np.ndarray:
    n = len(values)
    if n == 0:
        return np.zeros(0, dtype=int)
    mean = float(np.sum(values)) / n
    var = float(np.sum((values - mean) ** 2)) / n
    std = math.sqrt(var) if var > 0 else 1.0
    flags = np.zeros(n, dtype=int)
    for i in range(n):
        z = abs(values[i] - mean) / std
        if z > threshold:
            flags[i] = 1
    return flags


def iqr_detect(values: np.ndarray, k: float = 1.5) -> np.ndarray:
    n = len(values)
    if n == 0:
        return np.zeros(0, dtype=int)
    sorted_v = np.sort(values)

    def percentile(p: float) -> float:
        idx = (n - 1) * p
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return float(sorted_v[lo])
        frac = idx - lo
        return float(sorted_v[lo]) * (1 - frac) + float(sorted_v[hi]) * frac

    q1, q3 = percentile(0.25), percentile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    flags = np.zeros(n, dtype=int)
    for i in range(n):
        if values[i] < lo or values[i] > hi:
            flags[i] = 1
    return flags


def moving_avg_detect(values: np.ndarray, window: int = 30, threshold: float = 3.0) -> np.ndarray:
    n = len(values)
    flags = np.zeros(n, dtype=int)
    if n == 0:
        return flags
    half = max(1, window // 2)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        win = values[lo:hi]
        m = float(np.mean(win))
        s = float(np.std(win))
        if s == 0:
            continue
        if abs(values[i] - m) / s > threshold:
            flags[i] = 1
    return flags


def ewma_detect(values: np.ndarray, alpha: float = 0.2, threshold: float = 3.0) -> np.ndarray:
    n = len(values)
    flags = np.zeros(n, dtype=int)
    if n == 0:
        return flags
    s = float(values[0])
    var = 0.0
    for i in range(1, n):
        diff = float(values[i]) - s
        if math.sqrt(var) > 0 and abs(diff) / math.sqrt(var) > threshold:
            flags[i] = 1
        s = alpha * float(values[i]) + (1 - alpha) * s
        var = alpha * (diff ** 2) + (1 - alpha) * var
    return flags


def kmeans_detect(matrix: np.ndarray, k: int = 3, max_iter: int = 50,
                  threshold_pct: float = 95.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n, d = matrix.shape
    if n == 0:
        return np.zeros(0, dtype=int)
    init_idx = rng.choice(n, size=min(k, n), replace=False)
    centroids = matrix[init_idx].astype(float).copy()

    labels = np.zeros(n, dtype=int)
    for _ in range(max_iter):
        dists = np.zeros((n, len(centroids)))
        for j in range(len(centroids)):
            diff = matrix - centroids[j]
            dists[:, j] = np.sqrt(np.sum(diff * diff, axis=1))
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(len(centroids)):
            mask = labels == j
            if np.any(mask):
                centroids[j] = matrix[mask].mean(axis=0)

    nearest = np.min(dists, axis=1)
    cutoff = float(np.percentile(nearest, threshold_pct))
    flags = (nearest > cutoff).astype(int)
    return flags


def hampel_detect(values: np.ndarray, window: int = 15, n_sigmas: float = 3.0) -> np.ndarray:
    n = len(values)
    flags = np.zeros(n, dtype=int)
    if n == 0:
        return flags
    half = max(1, window // 2)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        win = values[lo:hi]
        med = float(np.median(win))
        mad = float(np.median(np.abs(win - med)))
        sigma = 1.4826 * mad
        if sigma > 0 and abs(values[i] - med) > n_sigmas * sigma:
            flags[i] = 1
    return flags

@dataclass
class Metrics:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    @property
    def accuracy(self) -> float:
        total = self.tp + self.fp + self.tn + self.fn
        return (self.tp + self.tn) / total if total > 0 else 0.0


def compute_metrics(predicted: np.ndarray, actual: np.ndarray) -> Metrics:
    m = Metrics()
    for p, a in zip(predicted.tolist(), actual.tolist()):
        if p == 1 and a == 1:
            m.tp += 1
        elif p == 1 and a == 0:
            m.fp += 1
        elif p == 0 and a == 0:
            m.tn += 1
        else:
            m.fn += 1
    return m

ALGORITHMS: dict[str, Callable] = {
    "Z-оцінка": "zscore",
    "Міжквартильний розмах (IQR)": "iqr",
    "Ковзне середнє ± kσ": "movavg",
    "EWMA (експоненційне зважене)": "ewma",
    "Фільтр Гампеля (медіана + MAD)": "hampel",
    "k-середніх (кластеризація)": "kmeans",
}


def run_algorithm(name: str, df: pd.DataFrame, params: dict) -> np.ndarray:
    if name == "zscore":
        return zscore_detect(df["bytes_per_s"].values, threshold=params["thr"])
    if name == "iqr":
        return iqr_detect(df["bytes_per_s"].values, k=params["k"])
    if name == "movavg":
        return moving_avg_detect(df["bytes_per_s"].values, window=params["win"], threshold=params["thr"])
    if name == "ewma":
        return ewma_detect(df["bytes_per_s"].values, alpha=params["alpha"], threshold=params["thr"])
    if name == "hampel":
        return hampel_detect(df["bytes_per_s"].values, window=params["win"], n_sigmas=params["thr"])
    if name == "kmeans":
        m = df[["bytes_per_s", "packets_per_s", "conns_per_s"]].values.astype(float)
        # Нормалізація
        mu, sd = m.mean(axis=0), m.std(axis=0) + 1e-9
        m = (m - mu) / sd
        return kmeans_detect(m, k=params["k_clusters"], threshold_pct=params["pct"])
    return np.zeros(len(df), dtype=int)


def streamlit_app() -> None:
    st.set_page_config(page_title="Виявлення аномалій трафіку", layout="wide")
    st.title("Інтерактивна система виявлення аномалій у мережевому трафіку")
    st.caption("Курсова робота — Алгоритмізація та програмування")

    with st.sidebar:
        st.header("Параметри генерації трафіку")
        n_points = st.slider("Кількість точок", 200, 5000, 1440, 100)
        anomaly_rate = st.slider("Частка аномалій", 0.0, 0.1, 0.02, 0.005)
        noise = st.slider("Шум", 0.0, 0.3, 0.08, 0.01)
        seed = st.number_input("Seed", 0, 9999, 42)
        regen = st.button("Перегенерувати трафік")

        st.header("Алгоритм")
        algo_label = st.selectbox("Метод", list(ALGORITHMS.keys()))
        algo_id = ALGORITHMS[algo_label]
        params = {}
        if algo_id == "zscore":
            params["thr"] = st.slider("Поріг (σ)", 1.0, 5.0, 3.0, 0.1)
        elif algo_id == "iqr":
            params["k"] = st.slider("Коефіцієнт k", 0.5, 4.0, 1.5, 0.1)
        elif algo_id == "movavg":
            params["win"] = st.slider("Вікно", 5, 200, 30, 5)
            params["thr"] = st.slider("Поріг (σ)", 1.0, 5.0, 3.0, 0.1)
        elif algo_id == "ewma":
            params["alpha"] = st.slider("α", 0.01, 0.5, 0.2, 0.01)
            params["thr"] = st.slider("Поріг (σ)", 1.0, 5.0, 3.0, 0.1)
        elif algo_id == "hampel":
            params["win"] = st.slider("Вікно", 5, 100, 15, 2)
            params["thr"] = st.slider("Поріг (σ)", 1.0, 5.0, 3.0, 0.1)
        elif algo_id == "kmeans":
            params["k_clusters"] = st.slider("k (кількість кластерів)", 2, 8, 3)
            params["pct"] = st.slider("Перцентиль порогу", 80.0, 99.5, 95.0, 0.5)

    if "df" not in st.session_state or regen:
        cfg = TrafficConfig(
            n_points=int(n_points),
            anomaly_rate=float(anomaly_rate),
            noise_sigma=float(noise),
            seed=int(seed),
        )
        st.session_state["df"] = generate_traffic(cfg)

    df = st.session_state["df"]

    t0 = time.perf_counter()
    flags = run_algorithm(algo_id, df, params)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    metrics = compute_metrics(flags, df["is_anomaly_true"].values)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Precision", f"{metrics.precision:.3f}")
    c2.metric("Recall", f"{metrics.recall:.3f}")
    c3.metric("F1", f"{metrics.f1:.3f}")
    c4.metric("Виявлено", int(flags.sum()))
    c5.metric("Час, мс", f"{elapsed_ms:.1f}")

    st.subheader("Часовий ряд та виявлені аномалії")
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax[0].plot(df["timestamp"], df["bytes_per_s"], lw=0.8, label="Байт/с")
    anom_idx = np.where(flags == 1)[0]
    ax[0].scatter(df["timestamp"].iloc[anom_idx], df["bytes_per_s"].iloc[anom_idx],
                  color="red", s=20, label="Виявлено", zorder=3)
    ax[0].set_ylabel("Байт/с")
    ax[0].legend(loc="upper right")
    ax[0].grid(alpha=0.3)

    ax[1].plot(df["timestamp"], df["packets_per_s"], lw=0.8, color="green", label="Пакетів/с")
    ax[1].plot(df["timestamp"], df["conns_per_s"], lw=0.8, color="orange", label="З'єднань/с")
    ax[1].set_ylabel("Інтенсивність")
    ax[1].legend(loc="upper right")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader("Порівняння всіх алгоритмів на поточних даних")
    rows = []
    default_params = {
        "zscore": {"thr": 3.0},
        "iqr": {"k": 1.5},
        "movavg": {"win": 30, "thr": 3.0},
        "ewma": {"alpha": 0.2, "thr": 3.0},
        "hampel": {"win": 15, "thr": 3.0},
        "kmeans": {"k_clusters": 3, "pct": 95.0},
    }
    for label, key in ALGORITHMS.items():
        t0 = time.perf_counter()
        f = run_algorithm(key, df, default_params[key])
        dt_ms = (time.perf_counter() - t0) * 1000
        m = compute_metrics(f, df["is_anomaly_true"].values)
        rows.append({
            "Алгоритм": label,
            "Precision": round(m.precision, 3),
            "Recall": round(m.recall, 3),
            "F1": round(m.f1, 3),
            "Виявлено": int(f.sum()),
            "Час, мс": round(dt_ms, 1),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    with st.expander("Згенеровані дані (фрагмент)"):
        st.dataframe(df.head(50))

    st.subheader("Експорт результатів")
    out_df = df.copy()
    out_df["is_anomaly_pred"] = flags
    csv = out_df.to_csv(index=False).encode("utf-8")
    st.download_button("Завантажити CSV", csv, "traffic_anomalies.csv", "text/csv")

def console_mode() -> None:
    print("=" * 60)
    print("ВИЯВЛЕННЯ АНОМАЛІЙ У МЕРЕЖЕВОМУ ТРАФІКУ")
    print("=" * 60)
    cfg = TrafficConfig()
    df = generate_traffic(cfg)
    print(f"Згенеровано {len(df)} точок, із них аномалій: {int(df['is_anomaly_true'].sum())}")
    print()

    default_params = {
        "zscore": {"thr": 3.0},
        "iqr": {"k": 1.5},
        "movavg": {"win": 30, "thr": 3.0},
        "ewma": {"alpha": 0.2, "thr": 3.0},
        "hampel": {"win": 15, "thr": 3.0},
        "kmeans": {"k_clusters": 3, "pct": 95.0},
    }
    print(f"{'Алгоритм':<35}{'Prec':>8}{'Rec':>8}{'F1':>8}{'TP':>6}{'FP':>6}{'мс':>8}")
    print("-" * 79)
    for label, key in ALGORITHMS.items():
        t0 = time.perf_counter()
        f = run_algorithm(key, df, default_params[key])
        dt = (time.perf_counter() - t0) * 1000
        m = compute_metrics(f, df["is_anomaly_true"].values)
        print(f"{label:<35}{m.precision:>8.3f}{m.recall:>8.3f}{m.f1:>8.3f}"
              f"{m.tp:>6}{m.fp:>6}{dt:>8.1f}")
    print()
    out_path = "anomaly_report.csv"
    df.to_csv(out_path, index=False)
    print(f"Збережено: {out_path}")


def main() -> None:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx() is not None:
            streamlit_app()
            return
    except Exception:
        pass
    console_mode()


if __name__ == "__main__":
    main()
