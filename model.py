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

# ─── Grid constants (set by evaluate.py via import, do NOT change here) ────────
GRID_SIZE = 120   # spatial grid NxN (evaluate.py may override)
N_STEPS   = 1000  # timesteps for DE evaluation (evaluate.py may override)
DT        = 0.05  # timestep (s, non-dimensional)
DX        = 1.0   # grid spacing


def run_simulation(params, grid_size=GRID_SIZE, n_steps=N_STEPS, dt=DT, dx=DX):
    """
    Keller-Segel chemotaxis model — starting topology.

    Two coupled PDEs:
      ∂b/∂t = Db·∇²b  −  χ·∇·(b·∇n)  +  μ·b·n        [bacteria]
      ∂n/∂t = Dn·∇²n  −  γ·b·n                         [nutrient]

    Branching mechanism:
      When χ/Db >> 1, bacteria strongly follow nutrient gradients.
      Nutrient-depleted regions behind the front create a Turing-like instability
      that amplifies small perturbations into finger-shaped branches.
      The number and shape of branches depend on χ, Db, Dn, and the growth/consumption balance.
    """

    Db    = params['Db']     # bacterial random motility coefficient
    Dn    = params['Dn']     # nutrient diffusion coefficient
    chi   = params['chi']    # chemotaxis sensitivity (bacteria move up nutrient gradient)
    mu    = params['mu']     # bacterial growth rate (per nutrient unit per time)
    gamma = params['gamma']  # nutrient consumption rate per bacterium
    b0    = params['b0']     # initial bacterial density at inoculation point

    # ── Numerical stability check ──────────────────────────────────────────────
    max_diff = max(Db, Dn)
    if max_diff * dt / (dx ** 2) > 0.45:
        return None  # unstable — DE will learn to avoid this region

    # ── Initialize fields ──────────────────────────────────────────────────────
    b = np.zeros((grid_size, grid_size), dtype=np.float64)
    n = np.ones((grid_size, grid_size), dtype=np.float64)   # nutrient: uniform at t=0

    # Inoculate a small central patch
    cx, cy = grid_size // 2, grid_size // 2
    r_seed = max(2, grid_size // 30)
    b[cx - r_seed:cx + r_seed, cy - r_seed:cy + r_seed] = b0

    # Add tiny noise to break perfect symmetry (allows branches to form)
    rng = np.random.default_rng(seed=42)
    b += rng.uniform(0, b0 * 0.01, (grid_size, grid_size))
    b = np.clip(b, 0, None)

    # ── Save frames for animation (20 snapshots) ──────────────────────────────
    save_interval = max(1, n_steps // 20)
    frames = []

    # ── Time integration (explicit finite differences) ────────────────────────
    for step in range(n_steps):

        # Laplacian of b and n (periodic boundary)
        lap_b = (np.roll(b, 1, 0) + np.roll(b, -1, 0) +
                 np.roll(b, 1, 1) + np.roll(b, -1, 1) - 4 * b) / dx**2

        lap_n = (np.roll(n, 1, 0) + np.roll(n, -1, 0) +
                 np.roll(n, 1, 1) + np.roll(n, -1, 1) - 4 * n) / dx**2

        # Chemotaxis: −χ ∇·(b ∇n)
        # Central-difference gradient of n
        dn_dx = (np.roll(n, -1, 1) - np.roll(n, 1, 1)) / (2 * dx)
        dn_dy = (np.roll(n, -1, 0) - np.roll(n, 1, 0)) / (2 * dx)

        # Flux components
        flux_x = chi * b * dn_dx
        flux_y = chi * b * dn_dy

        # Divergence of flux
        div_chemo = ((np.roll(flux_x, -1, 1) - np.roll(flux_x, 1, 1)) / (2 * dx) +
                     (np.roll(flux_y, -1, 0) - np.roll(flux_y, 1, 0)) / (2 * dx))

        # Growth (nutrient-limited)
        growth = mu * b * n

        # Updates
        db = dt * (Db * lap_b - div_chemo + growth)
        dn = dt * (Dn * lap_n - gamma * b * n)

        b = np.clip(b + db, 0, None)
        n = np.clip(n + dn, 0, 1)

        if step % save_interval == 0:
            frames.append(b.copy())

    frames.append(b.copy())  # always include final frame

    return {'b': b, 'n': n, 'frames': frames}
