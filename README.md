# Bacterial Colony Autoresearch

**An AI agent that discovers the mathematical conditions for bacterial pattern formation. Every model topology and parameter set is found autonomously — no human touched the equations.**

---

## Latest Results

> *This section is updated automatically by the AI agent after every experiment.*

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| **Score** | **1.000** | ≥ 0.90 | **PASS** |
| Fractal dimension | 1.590 | > 1.5 | PASS |
| Branch count | 14 | > 5 | PASS |
| Spread area | 0.095 | 0.04–0.45 | PASS |
| Density contrast | 5.419 | > 3.0 | PASS |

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
| 42f5a1a | **1.000** | KS + density-dep motility + quorum sensing | **5/5** | χ/Db=287, Dn/Db=559, δ=0.62 |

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
∂b/∂t = ∇·(Db_eff·∇b)  −  χ·∇·(b·∇n)  +  μ·b·n/(1+kq·b)   [bacteria]
∂n/∂t = Dn·∇²n  −  γ·b·n                                      [nutrient]

where Db_eff = Db / (1 + δ·b)   — crowded cells slow down
```

**Key insight**: Density-dependent motility (`δ=0.62`) was the critical addition. It prevents the colony from flooding the grid and keeps branch tips sharp. Quorum sensing (`kq`) had minimal effect at the optimized value.

---

## Key Ratios (Discovered)

| Ratio | Value | Meaning |
|-------|-------|---------|
| χ/Db | 287.2 | Chemotaxis dominance (>5 → branching) |
| Dn/Db | 558.8 | Long-range gradient strength |
| μ/γ | 0.063 | Growth vs. consumption balance |
| δ | 0.62 | Density-dependent motility strength |

---

## Technology

- **Model**: Keller-Segel PDE (explicit finite differences, numpy)
- **Optimizer**: Differential Evolution (16 EC2 workers)
- **Grid**: 200×200 (final), 120×120 (DE search)
- **Process**: AI designs topology → DE finds parameters → evaluator scores morphology
