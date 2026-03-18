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
    Keller-Segel with density-dependent motility + quorum sensing + starvation death.

    Two coupled PDEs:
      ∂b/∂t = ∇·(Db_eff·∇b) − χ·∇·(b·∇n) + μ·b·n·allee/(1+kq·b) − d·b·(1−n)
      ∂n/∂t = Dn·∇²n − γ·b·n

    Key mechanisms:
    - Density-dependent motility Db/(1+δ·b): sharp branch tips
    - Allee effect b/(b+0.01): prevents background noise growth
    - Quorum sensing 1/(1+kq·b): caps growth at high density
    - Starvation death d·b·(1−n): clears bacteria behind front → density contrast
    """

    Db    = params['Db']
    Dn    = params['Dn']
    chi   = params['chi']
    mu    = params['mu']
    gamma = params['gamma']
    b0    = params['b0']
    delta = params['delta']    # density-dependent motility strength
    kq    = params['kq']       # quorum sensing saturation
    d_death = params['d_death']  # starvation death rate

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

    # Noise only at seed to break symmetry — NO global noise
    # (any global noise grows exponentially to fill the grid)
    rng = np.random.default_rng(seed=42)
    noise_r = r_seed + 3
    noise_patch = rng.uniform(0, b0 * 0.1,
                              (2 * noise_r, 2 * noise_r))
    b[cx - noise_r:cx + noise_r, cy - noise_r:cy + noise_r] += noise_patch
    b = np.clip(b, 0, None)

    # ── Save frames for animation (20 snapshots) ──────────────────────────────
    save_interval = max(1, n_steps // 20)
    frames = []

    # ── Time integration (explicit finite differences) ────────────────────────
    for step in range(n_steps):

        # Density-dependent effective diffusion
        Db_eff = Db / (1.0 + delta * b)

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

        # Nutrient Laplacian
        lap_n = (np.roll(n, 1, 0) + np.roll(n, -1, 0) +
                 np.roll(n, 1, 1) + np.roll(n, -1, 1) - 4 * n) / dx**2

        # Chemotaxis: −χ ∇·(b ∇n)
        dn_dx = (np.roll(n, -1, 1) - np.roll(n, 1, 1)) / (2 * dx)
        dn_dy = (np.roll(n, -1, 0) - np.roll(n, 1, 0)) / (2 * dx)

        flux_x = chi * b * dn_dx
        flux_y = chi * b * dn_dy

        div_chemo = ((np.roll(flux_x, -1, 1) - np.roll(flux_x, 1, 1)) / (2 * dx) +
                     (np.roll(flux_y, -1, 0) - np.roll(flux_y, 1, 0)) / (2 * dx))

        # Growth with quorum sensing + Allee effect
        # Allee: growth requires minimum local density (prevents background noise from growing)
        # At b=0.001, allee_factor ≈ 0.09; at b=0.1, allee_factor ≈ 0.91
        allee_factor = b / (b + 0.01)
        growth = mu * b * n * allee_factor / (1.0 + kq * b)

        # Starvation death: bacteria die where nutrients are depleted
        # Creates empty space behind advancing front → density contrast
        death = d_death * b * (1.0 - n)

        # Updates
        db = dt * (diff_b - div_chemo + growth - death)
        dn = dt * (Dn * lap_n - gamma * b * n)

        b = np.clip(b + db, 0, None)
        n = np.clip(n + dn, 0, 1)

        if step % save_interval == 0:
            frames.append(b.copy())

    frames.append(b.copy())

    return {'b': b, 'n': n, 'frames': frames}
