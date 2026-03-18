# Bacterial Colony Autoresearch

**An AI agent that discovers the mathematical conditions for bacterial pattern formation. Every model topology and parameter set is found autonomously — no human touched the equations.**

---

## Latest Results

> *This section is updated automatically by the AI agent after every experiment.*

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| Score | — | ≥ 0.90 | — |
| Fractal dimension | — | > 1.5 | — |
| Branch count | — | > 5 | — |
| Spread area | — | 0.04–0.45 | — |
| Density contrast | — | > 3.0 | — |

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
| — | — | baseline | — | — |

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
∂b/∂t = Db·∇²b  −  χ·∇·(b·∇n)  +  μ·b·n       [bacteria]
∂n/∂t = Dn·∇²n  −  γ·b·n                        [nutrient]
```

*The AI may add biological mechanisms (quorum sensing, density-dependent motility, waste inhibitors) when the base model cannot achieve the target.*

---

## Key Ratios (Discovered)

| Ratio | Value | Meaning |
|-------|-------|---------|
| χ/Db | — | Chemotaxis dominance (>5 → branching) |
| Dn/Db | — | Long-range gradient strength |
| μ/γ | — | Growth vs. consumption balance |

---

## Technology

- **Model**: Keller-Segel PDE (explicit finite differences, numpy)
- **Optimizer**: Differential Evolution (16 EC2 workers)
- **Grid**: 200×200 (final), 120×120 (DE search)
- **Process**: AI designs topology → DE finds parameters → evaluator scores morphology
