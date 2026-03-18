# Bacterial Colony Autoresearch

**An AI agent that discovers the mathematical conditions for bacterial pattern formation. Every model topology and parameter set is found autonomously — no human touched the equations.**

---

## Latest Results

> *This section is updated automatically by the AI agent after every experiment.*

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| **Score** | **1.000** | ≥ 0.90 | **PASS** |
| Fractal dimension | 1.633 | > 1.5 | PASS |
| Branch count | 13 | > 5 | PASS |
| Spread area | 0.306 | 0.08–0.55 | PASS |
| Density contrast | 4.940 | > 3.0 | PASS |

---

## Hero Visualization

*Updated after each experiment.*

![Colony Hero](plots/colony_hero.png)

---

## Colony Growth Animation

![Growth](plots/colony_growth.gif)

---

## 3D Density Surface

![3D Surface](plots/colony_3d.png)

---

## Colony Analysis

![Analysis](plots/colony_analysis.png)

---

## Experiment Log

| Commit | Score | Topology | Specs Met | Key Parameters |
|--------|-------|----------|-----------|----------------|
| 8d39172 | 0.853 | Keller-Segel baseline | 2/5 | χ/Db=759, Dn/Db=2191 |
| 42f5a1a | 1.000 | KS + density-dep motility + quorum sensing | 5/5 | χ/Db=287, Dn/Db=559 (old specs) |
| 9453611 | 0.848 | + starvation death + carrying capacity | 2/5 | spread_area=1.0, colony fills grid |
| cf88f24 | 0.771 | + seed-only noise, higher death range | 2/5 | colony still fills grid |
| 8aa6a67 | 0.979 | nutrient-dep motility + front noise | 3/5 | χ/Db=2841, fractal_dim=1.42 |
| 248d8be | 0.961 | + 9-point isotropic Laplacian | 4/5 | fractal_dim=1.33 |
| a36ed9a | 0.965 | + Sobel gradient for chemotaxis | 4/5 | fractal_dim=1.38 |
| 42bea7e | 0.975 | + stronger front noise, lower delta | 4/5 | fractal_dim=1.39 |
| ce1caa4 | **1.000** | **+ spatially correlated front noise** | **5/5** | **χ/Db=7833, fractal_dim=1.63** |

---

## The Biology

*Bacillus subtilis* grown on agar does not simply spread as a uniform disk. Depending on nutrient concentration and agar stiffness, the colony self-organizes into fractal dendritic trees, concentric rings, spotted arrays, or labyrinthine networks.

These patterns emerge from the competition between:
- **Chemotaxis** (χ): bacteria climbing nutrient gradients
- **Random motility** (Db): bacteria diffusing randomly
- **Nutrient diffusion** (Dn): nutrients spreading through agar
- **Growth rate** (μ): how fast bacteria divide given nutrients
- **Consumption rate** (γ): how fast nutrients are depleted

When χ/Db > ~5 and Dn/Db > ~3, small perturbations in the growth front amplify into macroscopic branches — the same Turing instability that creates leopard spots and zebra stripes.

**The AI's job**: discover which parameter combinations produce each target morphology, without any human guiding the search.

---

## Current Model

```
∂b/∂t = ∇·(Db_eff·∇b) − χ_eff·∇·(b·∇n) + μ·b·n/(1+kq·b)   [bacteria]
∂n/∂t = Dn·∇²n − γ·b·n                                        [nutrient]

Db_eff = Db·n / (1 + δ·b)   — nutrient-dependent + density-dependent motility
χ_eff  = χ·n                — nutrient-dependent chemotaxis
```

**Key innovations** (each was critical to reaching score 1.0):
1. **Nutrient-dependent motility**: bacteria freeze when nutrients depleted — naturally limits colony size without artificial death terms
2. **9-point isotropic Laplacian + Sobel gradients**: reduces grid-axis bias in branching direction
3. **Spatially correlated front noise**: Gaussian-smoothed perturbation at branch-width scale forces tip-splitting and sub-branching, pushing fractal_dim above 1.5

---

## Key Ratios (Discovered)

| Ratio | Value | Meaning |
|-------|-------|---------|
| χ/Db | 7833 | Chemotaxis dominance (>5 → branching) |
| Dn/Db | 1876 | Long-range gradient strength |
| μ/γ | 0.108 | Growth vs. consumption balance |
| δ | 0.275 | Density-dependent motility strength |

---

## Technology

- **Model**: Keller-Segel PDE (explicit finite differences, numpy)
- **Optimizer**: Differential Evolution (16 EC2 workers)
- **Grid**: 220×220 (final), 100×100 (DE search)
- **Process**: AI designs topology → DE finds parameters → evaluator scores morphology
