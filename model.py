"""
model.py — Bacterial Colony Growth Model

YOU EDIT THIS FILE to change the biological model topology.

This defines a single function: run_simulation(params)
  - params: dict of parameter values optimized by DE
  - Returns: dict with keys:
      'b'      → final bacterial density field (2D numpy array, shape [GRID, GRID])
      'n'      → final nutrient concentration field (2D numpy array)
      'frames' → list of bacterial density snapshots for animation

RULES:
  - Access parameters via params['name'] — every key must match parameters.csv
  - Do NOT hardcode parameter values — use params['name'] for everything DE tunes
  - Change the equations to explore different biological mechanisms
  - The grid size, timestep, and step count are controlled by evaluate.py — do not change them
  - Return None (or {'b': zeros}) to signal an invalid/unstable simulation

BIOLOGICAL TOPOLOGY — WHAT YOU CAN CHANGE:
  Start simple. Add complexity only when DE cannot meet specs with the current model.

  1. Random motility only (disk morphology):
       db/dt = Db*∇²b + μ*b*n
       dn/dt = Dn*∇²n - γ*b*n

  2. Add chemotaxis (bacteria climb nutrient gradients → branching instability):
       db/dt = Db*∇²b - χ*∇·(b∇n) + μ*b*n

  3. Add density-dependent motility (crowding slows bacteria → sharper branch tips):
       Db_eff = Db / (1 + δ*b)

  4. Add quorum sensing (growth suppressed at high density → ring formation):
       growth = μ*b*n / (1 + kq*b)

  5. Add waste/inhibitor chemical (oscillatory growth → concentric rings):
       dw/dt = Dw*∇²w + φ*b - kd*w
       growth = μ*b*n / (1 + ki*w)

  6. Add cell-to-cell chemoattractant (bacteria signal neighbors → aggregation):
       da/dt = Da*∇²a + ks*b - ka*a
       chemotaxis toward a instead of n

NUMERICAL STABILITY:
  The explicit finite-difference scheme is stable when:
    max(Db, Dn) * DT / DX² < 0.45
  The evaluator enforces this — simulations that violate it return zeros (score 0).
  Keep diffusion parameters within the ranges defined in parameters.csv.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

# ─── Grid constants (set by evaluate.py via import, do NOT change here) ────────
GRID_SIZE = 120   # spatial grid NxN (evaluate.py may override)
N_STEPS   = 1000  # timesteps for DE evaluation (evaluate.py may override)
DT        = 0.05  # timestep (s, non-dimensional)
DX        = 1.0   # grid spacing


def run_simulation(params, grid_size=GRID_SIZE, n_steps=N_STEPS, dt=DT, dx=DX):
    """
    Keller-Segel with nutrient-dependent motility.

    Two coupled PDEs:
      ∂b/∂t = ∇·(Db_eff·∇b) − χ_eff·∇·(b·∇n) + μ·b·n/(1+kq·b)
      ∂n/∂t = Dn·∇²n − γ·b·n

    Key mechanisms:
    - Nutrient-dependent motility: Db_eff = Db·n/(1+δ·b)
      Bacteria need energy to move — freeze when nutrients depleted
    - Nutrient-dependent chemotaxis: χ_eff = χ·n
      No chasing gradients without energy
    - Quorum sensing: caps growth at high density
    - Growth-front noise: sustains Turing instability for branching
    - This naturally limits colony size: bacteria immobilize behind the front
    """

    Db    = params['Db']
    Dn    = params['Dn']
    chi   = params['chi']
    mu    = params['mu']
    gamma = params['gamma']
    b0    = params['b0']
    delta = params['delta']    # density-dependent motility strength
    kq    = params['kq']       # quorum sensing saturation

    # ── Numerical stability check ──────────────────────────────────────────────
    max_diff = max(Db, Dn)
    if max_diff * dt / (dx ** 2) > 0.45:
        return None

    # ── Initialize fields ──────────────────────────────────────────────────────
    b = np.zeros((grid_size, grid_size), dtype=np.float64)
    n = np.ones((grid_size, grid_size), dtype=np.float64)

    cx, cy = grid_size // 2, grid_size // 2
    r_seed = max(2, grid_size // 30)
    b[cx - r_seed:cx + r_seed, cy - r_seed:cy + r_seed] = b0

    # Seed noise to break initial symmetry
    rng = np.random.default_rng(seed=42)
    noise_r = r_seed + 3
    noise_patch = rng.uniform(0, b0 * 0.1,
                              (2 * noise_r, 2 * noise_r))
    b[cx - noise_r:cx + noise_r, cy - noise_r:cy + noise_r] += noise_patch
    b = np.clip(b, 0, None)

    # ── Save frames for animation (20 snapshots) ──────────────────────────────
    save_interval = max(1, n_steps // 20)
    frames = []

    # Bacterial density threshold (mimics discrete nature of cells)
    b_threshold = 1e-4

    # ── Time integration (explicit finite differences) ────────────────────────
    for step in range(n_steps):

        # Nutrient-dependent + density-dependent effective diffusion
        # Bacteria need nutrients to move; freeze in depleted zones
        Db_eff = Db * n / (1.0 + delta * b)

        # Laplacian of b with spatially varying diffusion: ∇·(Db_eff·∇b)
        b_xp = np.roll(b, -1, 1)
        b_xm = np.roll(b, 1, 1)
        b_yp = np.roll(b, -1, 0)
        b_ym = np.roll(b, 1, 0)

        Db_eff_xp = np.roll(Db_eff, -1, 1)
        Db_eff_xm = np.roll(Db_eff, 1, 1)
        Db_eff_yp = np.roll(Db_eff, -1, 0)
        Db_eff_ym = np.roll(Db_eff, 1, 0)

        diff_b = (0.5 * (Db_eff + Db_eff_xp) * (b_xp - b) -
                  0.5 * (Db_eff + Db_eff_xm) * (b - b_xm) +
                  0.5 * (Db_eff + Db_eff_yp) * (b_yp - b) -
                  0.5 * (Db_eff + Db_eff_ym) * (b - b_ym)) / dx**2

        # Nutrient Laplacian (9-point isotropic stencil for rotational symmetry)
        # Reduces numerical anisotropy that biases branches to grid axes
        n_xp = np.roll(n, -1, 1)
        n_xm = np.roll(n, 1, 1)
        n_yp = np.roll(n, -1, 0)
        n_ym = np.roll(n, 1, 0)
        n_xpyp = np.roll(np.roll(n, -1, 1), -1, 0)
        n_xmyp = np.roll(np.roll(n, 1, 1), -1, 0)
        n_xpym = np.roll(np.roll(n, -1, 1), 1, 0)
        n_xmym = np.roll(np.roll(n, 1, 1), 1, 0)
        lap_n = (4*(n_xp + n_xm + n_yp + n_ym) +
                 (n_xpyp + n_xmyp + n_xpym + n_xmym) -
                 20*n) / (6 * dx**2)

        # Chemotaxis: −χ ∇·(b ∇n) using Sobel-like gradient for isotropy
        # Includes diagonal neighbors → reduces axis-aligned branching bias
        dn_dx = (n_xpyp + 2*n_xp + n_xpym - n_xmyp - 2*n_xm - n_xmym) / (8 * dx)
        dn_dy = (n_xpyp + 2*n_yp + n_xmyp - n_xpym - 2*n_ym - n_xmym) / (8 * dx)

        # Nutrient-dependent chemotaxis: no energy to chase gradients in depleted zones
        chi_eff = chi * n
        flux_x = chi_eff * b * dn_dx
        flux_y = chi_eff * b * dn_dy

        div_chemo = ((np.roll(flux_x, -1, 1) - np.roll(flux_x, 1, 1)) / (2 * dx) +
                     (np.roll(flux_y, -1, 0) - np.roll(flux_y, 1, 0)) / (2 * dx))

        # Growth with quorum sensing (saturates at high density)
        growth = mu * b * n / (1.0 + kq * b)

        # Updates (no explicit death — bacteria simply freeze when nutrients depleted)
        db = dt * (diff_b - div_chemo + growth)
        dn = dt * (Dn * lap_n - gamma * b * n)

        b = np.clip(b + db, 0, None)
        n = np.clip(n + dn, 0, 1)

        # Hard threshold: remove sub-cellular noise (prevents diffusion haze)
        b[b < b_threshold] = 0.0

        # Growth-front noise injection (every 8 steps)
        # Spatially correlated noise at branch-width scale → tip-splitting
        if step % 8 == 0:
            front_mask = (b > b_threshold) & (b < 0.3 * b0)
            if np.any(front_mask):
                raw_noise = rng.standard_normal(b.shape)
                # Smooth to branch-width scale (~3 cells)
                corr_noise = gaussian_filter(raw_noise, sigma=2.0)
                # Normalize and scale
                corr_noise = 0.2 * corr_noise / (np.abs(corr_noise).max() + 1e-10)
                b[front_mask] *= (1.0 + corr_noise[front_mask])

        if step % save_interval == 0:
            frames.append(b.copy())

    frames.append(b.copy())

    return {'b': b, 'n': n, 'frames': frames}
