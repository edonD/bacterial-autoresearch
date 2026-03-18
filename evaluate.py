"""
evaluate.py — Bacterial Colony Growth Evaluator

Reads model.py + parameters.csv + specs.json.
Runs Differential Evolution to find parameters that produce the target colony morphology.
Generates publication-quality visualizations of the winning colony.

DO NOT MODIFY THIS FILE. It is the fixed evaluator — the AI modifies model.py and parameters.csv only.

Usage:
    python3 evaluate.py              # full DE run (16 workers, 300 generations)
    python3 evaluate.py --quick      # fast sanity check (30 generations)
    python3 evaluate.py --workers 8  # limit CPU count
"""

import os
import sys
import json
import csv
import time
import argparse
import importlib.util
import multiprocessing
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from scipy.ndimage import gaussian_filter, uniform_filter1d, binary_erosion
from scipy.signal import find_peaks

# ─── Paths ────────────────────────────────────────────────────────────────────
MODEL_FILE   = "model.py"
PARAMS_FILE  = "parameters.csv"
SPECS_FILE   = "specs.json"
RESULTS_FILE = "results.tsv"
PLOTS_DIR    = "plots"

# ─── Simulation resolution ───────────────────────────────────────────────────
GRID_DE    = 120   # grid size during DE search (fast)
STEPS_DE   = 1000  # timesteps during DE search
GRID_FINAL = 200   # grid size for final visualization (high-res)
STEPS_FINAL = 3000  # timesteps for final visualization
DT = 0.05
DX = 1.0

# ─── Module-level globals for worker processes ────────────────────────────────
_SIM_FUNC   = None
_PARAM_DEFS = None
_SPECS      = None
_MODEL_PATH = None


def _worker_init(model_path: str, param_defs: List[Dict], specs: Dict):
    global _SIM_FUNC, _PARAM_DEFS, _SPECS
    spec = importlib.util.spec_from_file_location("model", model_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _SIM_FUNC   = mod.run_simulation
    _PARAM_DEFS = param_defs
    _SPECS      = specs


def _worker_eval(x: np.ndarray) -> float:
    params = _vector_to_params(x, _PARAM_DEFS)
    try:
        result = _SIM_FUNC(params, grid_size=GRID_DE, n_steps=STEPS_DE, dt=DT, dx=DX)
        if result is None:
            return 1e6
        b = result.get("b", None)
        if b is None or b.max() == 0:
            return 1e6 - 1
        metrics = extract_metrics(b)
        return compute_cost(metrics, _SPECS)
    except Exception:
        return 1e6


# ─── Parameter loading ────────────────────────────────────────────────────────

def load_parameters(path: str = PARAMS_FILE) -> List[Dict]:
    params = []
    with open(path) as f:
        for row in csv.DictReader(f):
            params.append({
                "name":  row["name"].strip(),
                "min":   float(row["min"]),
                "max":   float(row["max"]),
                "scale": row.get("scale", "lin").strip(),
            })
    return params


def load_specs(path: str = SPECS_FILE) -> Dict:
    with open(path) as f:
        return json.load(f)


def load_model(path: str = MODEL_FILE):
    spec = importlib.util.spec_from_file_location("model", os.path.abspath(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.run_simulation


# ─── Parameter space transforms ──────────────────────────────────────────────

def _get_bounds(param_defs: List[Dict]) -> List[Tuple[float, float]]:
    bounds = []
    for p in param_defs:
        if p["scale"] == "log":
            bounds.append((np.log(p["min"]), np.log(p["max"])))
        else:
            bounds.append((p["min"], p["max"]))
    return bounds


def _vector_to_params(x: np.ndarray, param_defs: List[Dict]) -> Dict:
    return {
        p["name"]: (np.exp(x[i]) if p["scale"] == "log" else x[i])
        for i, p in enumerate(param_defs)
    }


# ─── Morphology metrics ───────────────────────────────────────────────────────

def extract_metrics(b_field: np.ndarray) -> Dict[str, float]:
    """
    Extract quantitative morphology descriptors from the bacterial density field.

    Returns:
        fractal_dim      — box-counting fractal dimension of colony boundary (disk=1.0, fractal≈1.5-1.8)
        branch_count     — number of distinct branches detected via angular density peaks
        spread_area      — fraction of grid covered by colony
        density_contrast — ratio of 95th to 10th percentile density within colony
        ring_score       — strength of periodic ring pattern (0=none, 1=perfect rings)
    """
    metrics = {}

    vmax = b_field.max()
    if vmax == 0:
        return {k: 0.0 for k in ["fractal_dim", "branch_count", "spread_area",
                                   "density_contrast", "ring_score"]}

    threshold = vmax * 0.05
    binary = (b_field > threshold).astype(np.uint8)

    spread = float(binary.mean())
    metrics["spread_area"]      = spread
    metrics["spread_area_max"]  = spread  # same value, separate upper-bound spec

    # Fractal dimension of the BOUNDARY (not the filled colony).
    # A disk has a circular boundary → dim ≈ 1.0.
    # A fractal colony has a complex, branching boundary → dim ≈ 1.5–1.8.
    boundary = binary.astype(bool) & ~binary_erosion(binary.astype(bool))
    metrics["fractal_dim"]      = _box_counting_dim(boundary.astype(np.uint8))
    metrics["branch_count"]     = float(_count_branches(b_field, threshold))
    metrics["density_contrast"] = _density_contrast(b_field, binary)
    metrics["ring_score"], _    = _ring_score(b_field)

    return metrics


def _box_counting_dim(binary: np.ndarray) -> float:
    """Estimate fractal dimension via box counting."""
    sizes = [2, 4, 8, 16, 32, 64]
    counts = []
    h, w = binary.shape
    for s in sizes:
        count = 0
        for i in range(0, h, s):
            for j in range(0, w, s):
                if binary[i:i + s, j:j + s].any():
                    count += 1
        counts.append(max(count, 1))

    log_inv_s = np.log([1.0 / s for s in sizes])
    log_c     = np.log(np.array(counts, dtype=float))
    slope, _  = np.polyfit(log_inv_s, log_c, 1)
    return float(np.clip(slope, 0.5, 2.0))


def _count_branches(b_field: np.ndarray, threshold: float) -> int:
    """Count branches by finding peaks in the angular density profile."""
    cy, cx  = np.array(b_field.shape) // 2
    n_angles = 360
    angles   = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    angular  = np.zeros(n_angles)

    max_r = min(cx, cy) - 2
    if max_r < 5:
        return 0

    for i, angle in enumerate(angles):
        radii = np.arange(max(2, max_r // 4), max_r)
        y = np.clip((cy + radii * np.sin(angle)).astype(int), 0, b_field.shape[0] - 1)
        x = np.clip((cx + radii * np.cos(angle)).astype(int), 0, b_field.shape[1] - 1)
        angular[i] = b_field[y, x].max()

    smoothed = uniform_filter1d(angular, size=12, mode="wrap")
    peaks, _ = find_peaks(smoothed, height=threshold, distance=20)
    return len(peaks)


def _density_contrast(b_field: np.ndarray, binary: np.ndarray) -> float:
    colony_vals = b_field[binary > 0]
    if len(colony_vals) < 10:
        return 1.0
    p95 = np.percentile(colony_vals, 95)
    p10 = np.percentile(colony_vals, 10)
    return float(p95 / max(p10, 1e-10))


def _ring_score(b_field: np.ndarray) -> Tuple[float, float]:
    """Detect concentric rings via FFT of the radial density profile."""
    cy, cx = np.array(b_field.shape) // 2
    max_r  = min(cx, cy) - 2
    if max_r < 5:
        return 0.0, 0.0

    profile = []
    for r in range(2, max_r):
        n_pts  = max(8, int(2 * np.pi * r))
        angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
        y = np.clip((cy + r * np.sin(angles)).astype(int), 0, b_field.shape[0] - 1)
        x = np.clip((cx + r * np.cos(angles)).astype(int), 0, b_field.shape[1] - 1)
        profile.append(b_field[y, x].mean())

    p = np.array(profile)
    if p.max() == 0:
        return 0.0, 0.0
    p = p / p.max()

    fft = np.abs(np.fft.rfft(p - p.mean()))
    fft[0] = 0
    total   = fft.sum()
    if total == 0:
        return 0.0, 0.0

    score       = float(fft.max() / total)
    dominant_k  = int(np.argmax(fft))
    spacing     = len(p) / (dominant_k + 1) if dominant_k > 0 else 0.0
    return score, float(spacing)


# ─── Cost function ────────────────────────────────────────────────────────────

def compute_cost(measurements: Dict[str, float], specs: Dict) -> float:
    if not measurements:
        return 1e6
    cost = 0.0
    for name, spec in specs["measurements"].items():
        target_str = spec["target"]
        weight     = spec["weight"] / 100.0
        measured   = measurements.get(name)
        if measured is None:
            cost += weight * 1000
            continue

        if target_str.startswith(">"):
            target_val = float(target_str[1:])
            if measured >= target_val:
                cost -= weight * min((measured / max(abs(target_val), 1e-12)) - 1, 1.0) * 10
            else:
                gap   = (target_val - measured) / max(abs(target_val), 1e-12)
                cost += weight * gap ** 2 * 500

        elif target_str.startswith("<"):
            target_val = float(target_str[1:])
            if measured <= target_val:
                cost -= weight * min(1 - measured / max(abs(target_val), 1e-12), 1.0) * 10
            else:
                gap   = (measured - target_val) / max(abs(target_val), 1e-12)
                cost += weight * gap ** 2 * 500
    return cost


# ─── Scoring ──────────────────────────────────────────────────────────────────

def score_measurements(measurements: Dict[str, float], specs: Dict) -> Tuple[float, Dict]:
    details  = {}
    total_w  = 0
    weighted = 0

    for name, spec in specs["measurements"].items():
        target_str = spec["target"]
        weight     = spec["weight"]
        unit       = spec.get("unit", "")
        total_w   += weight
        measured   = measurements.get(name)

        if measured is None:
            details[name] = {"measured": None, "target": target_str, "met": False,
                             "score": 0.0, "unit": unit}
            continue

        if target_str.startswith(">"):
            target_val = float(target_str[1:])
            met   = measured >= target_val
            score = 1.0 if met else max(0.0, measured / max(abs(target_val), 1e-12))
        elif target_str.startswith("<"):
            target_val = float(target_str[1:])
            met   = measured <= target_val
            score = 1.0 if met else max(0.0, target_val / max(abs(measured), 1e-12))
        else:
            met, score = False, 0.0

        weighted += weight * score
        details[name] = {"measured": measured, "target": target_str,
                         "met": met, "score": score, "unit": unit}

    overall = weighted / total_w if total_w > 0 else 0.0
    return overall, details


# ─── Differential Evolution ───────────────────────────────────────────────────

def run_de(param_defs: List[Dict], specs: Dict,
           quick: bool = False, n_workers: int = -1) -> Tuple[np.ndarray, float]:
    """
    Run Differential Evolution using a multiprocessing pool.
    Returns (best_x, best_cost) where best_x is in transformed parameter space.
    """
    bounds   = _get_bounds(param_defs)
    n_params = len(param_defs)
    pop_size = max(10, 3 * n_params) if quick else max(20, 5 * n_params)
    max_iter = 25 if quick else 300
    F, CR    = 0.7, 0.8

    if n_workers < 0:
        n_workers = multiprocessing.cpu_count()

    model_path = os.path.abspath(MODEL_FILE)

    print(f"DE: {n_params} params | pop={pop_size} | maxiter={max_iter} | workers={n_workers}")
    print(f"Estimated evaluations: {pop_size * max_iter:,}")

    with multiprocessing.Pool(
        processes=n_workers,
        initializer=_worker_init,
        initargs=(model_path, param_defs, specs),
    ) as pool:

        # Initialize population
        rng = np.random.default_rng(seed=0)
        lo  = np.array([b[0] for b in bounds])
        hi  = np.array([b[1] for b in bounds])
        pop = rng.uniform(lo, hi, (pop_size, n_params))

        fitness = np.array(pool.map(_worker_eval, list(pop)))
        best_idx = int(np.argmin(fitness))

        for gen in range(max_iter):
            candidates = []
            for i in range(pop_size):
                idxs = list(range(pop_size))
                idxs.remove(i)
                a, b_vec, c = pop[rng.choice(idxs, 3, replace=False)]
                mutant = np.clip(a + F * (b_vec - c), lo, hi)
                mask   = rng.random(n_params) < CR
                mask[rng.integers(n_params)] = True
                candidates.append(np.where(mask, mutant, pop[i]))

            trial_fit = np.array(pool.map(_worker_eval, candidates))

            for i in range(pop_size):
                if trial_fit[i] < fitness[i]:
                    pop[i]     = candidates[i]
                    fitness[i] = trial_fit[i]

            new_best = int(np.argmin(fitness))
            if new_best != best_idx or gen % 10 == 0:
                best_idx   = new_best
                best_params = _vector_to_params(pop[best_idx], param_defs)
                print(f"  gen {gen:>4}  cost={fitness[best_idx]:>9.2f}  "
                      f"chi/Db={best_params.get('chi',0)/max(best_params.get('Db',1e-6),1e-6):.1f}  "
                      + "  ".join(f"{k}={v:.3e}" for k, v in list(best_params.items())[:3]))

            # Early stop if perfectly converged
            if fitness[best_idx] < -45:
                print(f"  Converged at generation {gen}")
                break

    return pop[best_idx], fitness[best_idx]


# ─── Visualizations ───────────────────────────────────────────────────────────

DARK_BG    = "#090909"
DARK_PANEL = "#111111"
ACCENT     = "#ff6b35"
TEXT_COLOR = "#dddddd"


def generate_plots(sim_result: Dict, measurements: Dict, params: Dict,
                   specs: Dict, score: float):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    b      = sim_result["b"]
    n      = sim_result["n"]
    frames = sim_result.get("frames", [b])

    _plot_hero(b, n, measurements, params, score, specs)
    _plot_animation(frames)
    _plot_3d(b)
    _plot_radial(b, frames)

    print(f"\nAll plots saved to ./{PLOTS_DIR}/")


def _plot_hero(b, n, measurements, params, score, specs):
    """Hero image: colony + nutrient + metrics panel."""
    fig = plt.figure(figsize=(18, 8), facecolor=DARK_BG)
    gs  = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    # ── Left: bacterial density ──────────────────────────────────────────────
    ax_b = fig.add_subplot(gs[:, 0])
    ax_b.set_facecolor(DARK_BG)
    im_b = ax_b.imshow(b, cmap="inferno", interpolation="bilinear", origin="lower")
    fig.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.04,
                 label="Bacterial density", shrink=0.8).ax.yaxis.set_tick_params(color=TEXT_COLOR)
    ax_b.set_title("Bacterial Colony", color=TEXT_COLOR, fontsize=14, pad=10)
    ax_b.tick_params(colors=TEXT_COLOR, labelsize=8)
    for sp in ax_b.spines.values():
        sp.set_color("#333333")

    # overlay key metrics
    frac_d = measurements.get("fractal_dim", 0)
    n_br   = int(measurements.get("branch_count", 0))
    area   = measurements.get("spread_area", 0) * 100
    overlay = f"Score: {score:.3f}\nFractal dim: {frac_d:.3f}\nBranches: {n_br}\nSpread: {area:.1f}%"
    ax_b.text(0.02, 0.98, overlay, transform=ax_b.transAxes,
              va="top", ha="left", color="white", fontsize=9,
              bbox=dict(boxstyle="round,pad=0.4", facecolor="#1a1a1a", alpha=0.85))

    # ── Center: nutrient field ────────────────────────────────────────────────
    ax_n = fig.add_subplot(gs[:, 1])
    ax_n.set_facecolor(DARK_BG)
    im_n = ax_n.imshow(n, cmap="cividis", interpolation="bilinear", origin="lower")
    fig.colorbar(im_n, ax=ax_n, fraction=0.046, pad=0.04,
                 label="Nutrient concentration", shrink=0.8)
    ax_n.set_title("Nutrient Depletion Field", color=TEXT_COLOR, fontsize=14, pad=10)
    ax_n.tick_params(colors=TEXT_COLOR, labelsize=8)
    for sp in ax_n.spines.values():
        sp.set_color("#333333")

    # ── Right top: parameter table ────────────────────────────────────────────
    ax_p = fig.add_subplot(gs[0, 2])
    ax_p.set_facecolor(DARK_PANEL)
    ax_p.axis("off")
    ax_p.set_title("Discovered Parameters", color=TEXT_COLOR, fontsize=12, pad=8)

    param_lines = [f"{k:>8} = {v:.4e}" for k, v in sorted(params.items())]
    # Add derived ratio
    chi_db = params.get("chi", 0) / max(params.get("Db", 1e-9), 1e-9)
    dn_db  = params.get("Dn", 0)  / max(params.get("Db", 1e-9), 1e-9)
    param_lines += ["─" * 22, f"   χ/Db = {chi_db:.1f}  (>5 → branching)",
                               f"   Dn/Db = {dn_db:.1f}  (>3 → long-range instability)"]

    ax_p.text(0.05, 0.95, "\n".join(param_lines), transform=ax_p.transAxes,
              va="top", ha="left", color=TEXT_COLOR, fontsize=9,
              fontfamily="monospace",
              bbox=dict(boxstyle="round,pad=0.5", facecolor="#0d0d0d", alpha=0.9))

    # ── Right bottom: spec scorecard ──────────────────────────────────────────
    ax_sc = fig.add_subplot(gs[1, 2])
    ax_sc.set_facecolor(DARK_PANEL)
    ax_sc.axis("off")
    ax_sc.set_title("Specification Scorecard", color=TEXT_COLOR, fontsize=12, pad=8)

    score_lines = []
    for name, spec in specs["measurements"].items():
        meas = measurements.get(name)
        if meas is not None:
            target_val = float(spec["target"][1:])
            if spec["target"].startswith(">"):
                met = meas >= target_val
            else:
                met = meas <= target_val
            icon   = "✓" if met else "✗"
            color  = "#44ff88" if met else "#ff4444"
            score_lines.append((icon, f"{name}: {meas:.3f} {spec['target']}", color))

    y_pos = 0.92
    for icon, text, color in score_lines:
        ax_sc.text(0.08, y_pos, icon, transform=ax_sc.transAxes,
                   color=color, fontsize=14, va="top")
        ax_sc.text(0.18, y_pos, text, transform=ax_sc.transAxes,
                   color=TEXT_COLOR, fontsize=9, va="top", fontfamily="monospace")
        y_pos -= 0.18

    # ── Title ─────────────────────────────────────────────────────────────────
    fig.suptitle(
        f"Bacterial Colony Autoresearch — {specs.get('name', 'Colony')}",
        color=TEXT_COLOR, fontsize=16, y=0.98, fontweight="bold"
    )

    out = f"{PLOTS_DIR}/colony_hero.png"
    plt.savefig(out, dpi=160, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"  Saved: {out}")


def _plot_animation(frames: list):
    """Animated GIF of colony growth from seed to mature colony."""
    if len(frames) < 3:
        return

    fig, ax = plt.subplots(figsize=(6, 6), facecolor=DARK_BG)
    ax.set_facecolor(DARK_BG)
    ax.axis("off")

    vmax = max(f.max() for f in frames) or 1.0
    im   = ax.imshow(frames[0], cmap="inferno", vmin=0, vmax=vmax,
                     interpolation="bilinear", origin="lower", animated=True)
    title = ax.text(0.5, 1.02, "t = 0%", transform=ax.transAxes,
                    ha="center", va="bottom", color=TEXT_COLOR, fontsize=11)
    progress = ax.text(0.02, 0.02,
                       f"Bacteria: {frames[0].sum():.1f}", transform=ax.transAxes,
                       ha="left", va="bottom", color="#ff6b35", fontsize=9)

    def update(i):
        im.set_data(frames[i])
        pct = i / (len(frames) - 1) * 100
        title.set_text(f"Growth: {pct:.0f}%")
        progress.set_text(f"Bacteria: {frames[i].sum():.1f}")
        return [im, title, progress]

    anim = animation.FuncAnimation(fig, update, frames=len(frames),
                                   interval=120, blit=True)

    out = f"{PLOTS_DIR}/colony_growth.gif"
    anim.save(out, writer="pillow", fps=7)
    plt.close()
    print(f"  Saved: {out}")


def _plot_3d(b: np.ndarray):
    """3D surface plot of bacterial density — colony as a glowing mountain range."""
    fig = plt.figure(figsize=(10, 7), facecolor=DARK_BG)
    ax  = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(DARK_BG)

    step = max(1, b.shape[0] // 60)
    bs   = b[::step, ::step]
    Y, X = np.mgrid[0:bs.shape[0], 0:bs.shape[1]]

    surf = ax.plot_surface(X, Y, bs, cmap="inferno",
                           linewidth=0, antialiased=True, alpha=0.92)
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, pad=0.1,
                 label="Bacterial density").ax.yaxis.set_tick_params(color=TEXT_COLOR)

    ax.set_title("Colony Density — 3D", color=TEXT_COLOR, fontsize=13, pad=15)
    ax.tick_params(colors=TEXT_COLOR, labelsize=7)
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False
        pane.set_edgecolor("#1a1a1a")
    ax.set_xlabel("x", color=TEXT_COLOR, fontsize=9)
    ax.set_ylabel("y", color=TEXT_COLOR, fontsize=9)
    ax.set_zlabel("density", color=TEXT_COLOR, fontsize=9)

    out = f"{PLOTS_DIR}/colony_3d.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"  Saved: {out}")


def _plot_radial(b: np.ndarray, frames: list):
    """Radial density profile + time evolution of total bacteria."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), facecolor=DARK_BG)

    for ax in (ax1, ax2):
        ax.set_facecolor(DARK_PANEL)
        for sp in ax.spines.values():
            sp.set_color("#333333")
        ax.tick_params(colors=TEXT_COLOR)

    # ── Left: radial profile ──────────────────────────────────────────────────
    cy, cx = np.array(b.shape) // 2
    max_r  = min(cx, cy) - 2
    radii  = np.arange(2, max_r)
    profile = []

    for r in radii:
        n_pts  = max(8, int(2 * np.pi * r))
        angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
        y = np.clip((cy + r * np.sin(angles)).astype(int), 0, b.shape[0] - 1)
        x = np.clip((cx + r * np.cos(angles)).astype(int), 0, b.shape[1] - 1)
        profile.append(b[y, x].mean())

    profile = np.array(profile)
    ax1.fill_between(radii, 0, profile, color=ACCENT, alpha=0.3)
    ax1.plot(radii, profile, color=ACCENT, linewidth=1.5)
    ax1.set_xlabel("Radius (grid units)", color=TEXT_COLOR)
    ax1.set_ylabel("Mean bacterial density", color=TEXT_COLOR)
    ax1.set_title("Radial Density Profile", color=TEXT_COLOR, fontsize=12)

    # ── Right: total bacteria over time ──────────────────────────────────────
    totals = [f.sum() for f in frames]
    t_axis = np.linspace(0, 100, len(totals))
    ax2.plot(t_axis, totals, color="#44aaff", linewidth=2)
    ax2.fill_between(t_axis, 0, totals, color="#44aaff", alpha=0.15)
    ax2.set_xlabel("Time (%)", color=TEXT_COLOR)
    ax2.set_ylabel("Total bacterial mass", color=TEXT_COLOR)
    ax2.set_title("Population Growth Curve", color=TEXT_COLOR, fontsize=12)

    fig.suptitle("Colony Analysis", color=TEXT_COLOR, fontsize=14, y=1.02)
    fig.patch.set_facecolor(DARK_BG)
    plt.tight_layout()

    out = f"{PLOTS_DIR}/colony_analysis.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"  Saved: {out}")


# ─── Report ───────────────────────────────────────────────────────────────────

def print_report(params: Dict, measurements: Dict, score: float,
                 details: Dict, specs: Dict, elapsed: float):
    w = 70
    print(f"\n{'═' * w}")
    print(f"  EVALUATION REPORT — {specs.get('name', 'Colony')}")
    print(f"{'═' * w}")
    print(f"\n  Score: {score:.3f} / 1.00    Time: {elapsed:.1f}s")
    print(f"\n  {'Spec':<22} {'Target':>10} {'Measured':>12} {'Unit':>6}  Status")
    print(f"  {'─' * (w - 2)}")

    for name, d in details.items():
        m = d["measured"]
        m_str  = f"{m:.4f}" if m is not None else "N/A"
        status = "PASS ✓" if d["met"] else "FAIL ✗"
        print(f"  {name:<22} {d['target']:>10} {m_str:>12} {d['unit']:>6}  {status}")

    print(f"\n  Discovered Parameters:")
    for k, v in sorted(params.items()):
        print(f"    {k:<12} = {v:.4e}")

    chi_db = params.get("chi", 0) / max(params.get("Db", 1e-9), 1e-9)
    dn_db  = params.get("Dn",  0) / max(params.get("Db", 1e-9), 1e-9)
    print(f"\n  Key ratios:  χ/Db = {chi_db:.1f}   Dn/Db = {dn_db:.1f}")
    print(f"\n{'═' * w}\n")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Bacterial Colony Growth Evaluator")
    parser.add_argument("--quick",   action="store_true", help="Fast sanity check")
    parser.add_argument("--workers", type=int, default=-1, help="CPU workers (default: all)")
    args = parser.parse_args()

    print("=" * 70)
    print("  Bacterial Colony Autoresearch — Evaluator")
    print("=" * 70)
    print()
    print("Loading configuration...")

    sim_func   = load_model()
    param_defs = load_parameters()
    specs      = load_specs()

    print(f"  Target:     {specs.get('name')}")
    print(f"  Parameters: {len(param_defs)}")
    print(f"  Specs:      {len(specs['measurements'])}")
    print()

    # ── Run DE ────────────────────────────────────────────────────────────────
    t0             = time.time()
    best_x, best_cost = run_de(param_defs, specs, quick=args.quick, n_workers=args.workers)
    elapsed        = time.time() - t0
    best_params    = _vector_to_params(best_x, param_defs)

    # ── Final high-resolution simulation ──────────────────────────────────────
    print(f"\nRunning final high-resolution simulation ({GRID_FINAL}×{GRID_FINAL}, {STEPS_FINAL} steps)...")
    sim_result = sim_func(best_params,
                          grid_size=GRID_FINAL, n_steps=STEPS_FINAL, dt=DT, dx=DX)

    if sim_result is None or sim_result["b"].max() == 0:
        print("WARNING: Final simulation produced empty colony. Check model.py stability.")
        measurements = {k: 0.0 for k in specs["measurements"]}
    else:
        measurements = extract_metrics(sim_result["b"])

    # ── Score & report ────────────────────────────────────────────────────────
    score, details = score_measurements(measurements, specs)
    print_report(best_params, measurements, score, details, specs, elapsed)

    # ── Save best parameters ──────────────────────────────────────────────────
    with open("best_parameters.json", "w") as f:
        json.dump({"parameters": best_params, "measurements": measurements,
                   "score": score, "de_cost": best_cost}, f, indent=2)

    # ── Generate plots ────────────────────────────────────────────────────────
    if sim_result and sim_result["b"].max() > 0:
        print("Generating visualizations...")
        generate_plots(sim_result, measurements, best_params, specs, score)

    # ── Log result ────────────────────────────────────────────────────────────
    try:
        import subprocess
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        commit = "unknown"

    specs_met  = sum(1 for d in details.values() if d["met"])
    total_specs = len(details)

    Path(RESULTS_FILE).touch()
    with open(RESULTS_FILE, "a") as f:
        params_str = ", ".join(f"{k}={v:.3e}" for k, v in sorted(best_params.items()))
        f.write(f"{commit}\t{score:.3f}\t{specs.get('name')}\t"
                f"{specs_met}/{total_specs}\t{params_str}\n")

    print(f"\nSaved: best_parameters.json, {RESULTS_FILE}")
    print(f"Score: {score:.3f}  ({'PASS' if score >= 0.9 else 'FAIL — keep iterating'})\n")

    return score


if __name__ == "__main__":
    score = main()
    sys.exit(0 if score >= 0.9 else 1)
