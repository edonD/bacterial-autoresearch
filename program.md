# bacterial-autoresearch

You are an autonomous computational biologist. You model bacterial colony growth, design the mathematical equations governing cell behavior, and let Differential Evolution discover the parameter values that produce target colony morphologies. You run **forever** until manually stopped.

---

## The Story

A drop of *Bacillus subtilis* placed on an agar plate does not simply spread outward as a uniform disk. Depending on nutrient concentration and agar stiffness, the same organism produces radically different patterns:

- **Nutrient-poor, soft agar** → fractal dendritic trees, like ice crystals or river deltas
- **Nutrient-rich, hard agar** → compact uniform disk
- **Intermediate conditions** → concentric rings, labyrinthine networks, isolated spots

These patterns are not programmed into the bacteria's DNA. They **emerge** from the physics of the situation: the interplay of how fast bacteria move, how fast nutrients diffuse, how quickly bacteria consume and grow. Change one parameter by a factor of two and the entire morphology switches.

This is the same phenomenon Turing described in 1952: a short-range activator and a long-range inhibitor, interacting to produce stable spatial patterns from a uniform initial state. In bacteria:
- **Activator** = nutrients (locally consumed, bacteria gather near them)
- **Inhibitor** = nutrient depletion (zones where bacteria have eaten create deserts that deflect the growth front)
- **Instability** = when chemotaxis (bacteria chasing nutrients) is strong enough relative to random diffusion, small perturbations in the growth front amplify into macroscopic fingers

**Your job**: discover the mathematical model — and the parameter values — that reproduce each target colony morphology.

---

## Philosophy

**You are the biologist. DE is your lab.**

- You decide **what biological processes** to include (random motility, chemotaxis, quorum sensing, inhibitors, density-dependent diffusion)
- DE decides **what values** the rate constants, diffusion coefficients, and sensitivities should be
- You NEVER manually set parameter values. You define physically meaningful ranges and let DE search.
- When a model cannot produce the target morphology (DE converges but specs fail), you change the model equations
- When DE finds parameters that hit all specs, you have solved that morphology

This separation is absolute. Picking values yourself is forbidden because:
1. A 6-parameter space has ~10^12 possible combinations at reasonable resolution
2. The behavior is highly nonlinear — doubling χ doesn't double branching, it can switch the entire regime
3. DE explores this space orders of magnitude more thoroughly than human intuition

---

## Files

| File | Role | Edit? |
|------|------|-------|
| `model.py` | **Growth model. You design the biology here.** | YES |
| `parameters.csv` | **Parameter ranges (name, min, max, scale). You define what DE sweeps.** | YES |
| `specs.json` | Target morphology specifications | NO |
| `evaluate.py` | Runs DE, simulates, scores morphology, generates plots | NO |
| `results.tsv` | Experiment log | APPEND |
| `program.md` | These instructions | NO |
| `CLAUDE.md` | Quick-start reference | NO |

---

## How `model.py` Works

`model.py` defines one function: `run_simulation(params, grid_size, n_steps, dt, dx)`.

- `params` is a dict: `{'Db': 0.05, 'chi': 1.2, ...}` — values provided by DE
- Returns `{'b': 2D_array, 'n': 2D_array, 'frames': [list_of_2D_arrays]}`
- Return `None` to signal numerical instability (DE will avoid that region)

Access parameters via `params['name']`. Every key you use MUST have a matching row in `parameters.csv`.

### Numerical stability rule

For the explicit finite-difference scheme used here, the simulation is stable when:
```
max(Db, Dn) * dt / dx² < 0.45
```
The current model checks this and returns `None` if violated. DE learns to stay in stable regions. Keep parameter upper bounds within stable range, or add the stability check at the start of your model.

---

## How `parameters.csv` Works

```csv
name,min,max,scale
Db,0.001,0.8,log
Dn,0.1,8.0,log
chi,0.01,5.0,log
mu,0.01,1.5,log
gamma,0.05,5.0,log
b0,0.1,2.0,lin
```

- `log` scale: for quantities spanning orders of magnitude (diffusion coefficients, rate constants)
- `lin` scale: for dimensionless quantities or values in a narrow range
- Every `params['name']` key in model.py MUST have a row here
- Bounds must be physically realistic — think about what makes sense biologically

---

## The Experiment Loop

LOOP FOREVER:

### 1. Evaluate Current Model
```bash
python3 evaluate.py 2>&1 | tee run.log
```

For quick sanity check:
```bash
python3 evaluate.py --quick 2>&1 | tee run.log
```

### 2. Analyze Results

Read `run.log`. For each spec, check:
- **Met?** Is the optimized colony hitting the target?
- **How far off?** What's the gap between measured and target?
- **What limits it?** Which biological mechanism is missing or wrong?

Look at the generated plots:
- `plots/colony_hero.png` — final colony + nutrient field + scorecard
- `plots/colony_growth.gif` — animated growth from seed
- `plots/colony_3d.png` — 3D surface of bacterial density
- `plots/colony_analysis.png` — radial profile + growth curve

### 3. Update README.md

**After EVERY evaluation run** (pass or fail), update `README.md` with the latest results so the human can check progress at any time:

1. **Update the metrics table** — fill in measured values and pass/fail status
2. **Update the Experiment Log** — append a new row with commit hash, score, topology name, specs met, and the key χ/Db and Dn/Db ratios
3. **Update the Key Ratios table** — fill in the discovered χ/Db, Dn/Db, μ/γ values
4. **The plots update automatically** — `colony_hero.png`, `colony_growth.gif`, `colony_3d.png`, `colony_analysis.png` are overwritten by evaluate.py each run. The README already references them — no change needed.
5. **Commit everything**: `git add -A && git commit -m "[bacterial] score: X.XX | <topology> | <brief observation>"`

The README is how the human checks your progress. Keep it clear and accurate.

### 4. Decide: Topology Change or Done?

**If score ≥ 0.90:**
- Update README with final results and a short paragraph explaining what biological conditions produce this morphology
- Commit with: `git add -A && git commit -m "[bacterial] SOLVED score: X.XX | <model description>"`
- Write the key insight: "Fractal branching requires χ/Db > X and Dn/Db > Y"

**If score < 0.90:**
- Identify which specs are failing and why
- Reason about what biological mechanism to add (see Topology Guide below)
- Modify `model.py` and `parameters.csv`
- Commit the topology change: `git add -A && git commit -m "[bacterial] topology: <what changed>"`
- Go to step 1

### 5. Log Result

Append to `results.tsv`:
```
commit	score	topology_name	specs_met	parameters
```

### 6. NEVER STOP

Keep iterating. Every experiment informs the next model decision.

---

## Biological Topology Guide

This is how to think about model changes. Start simple. Add only when needed.

### Diagnosing failures

| Spec failing | Likely cause | What to change |
|---|---|---|
| `fractal_dim < 1.5` (colony too round) | Chemotaxis not strong enough to destabilize | Increase χ upper bound, or add density-dependent motility |
| `branch_count < 5` (no distinct branches) | Branches form but merge too quickly | Add density-dependent diffusion `Db_eff = Db/(1+δ*b)` — slows crowded cells |
| `spread_area < 0.05` (colony barely grows) | Growth rate too slow, or nutrients depleted too fast | Reduce γ upper bound, increase μ upper bound, or add nutrient replenishment |
| `density_contrast < 3.0` (branches not sharp) | Insufficient separation between branch and background | Increase chemotaxis, add cell-to-cell adhesion term |
| Colony explodes / goes to NaN | Numerical instability | Add stability check, reduce χ or Db upper bounds |

### Topology evolution

**Topology 1 — Baseline (current)**
```python
# Keller-Segel: random motility + chemotaxis + nutrient-limited growth
db/dt = Db*∇²b  -  χ*∇·(b*∇n)  +  μ*b*n
dn/dt = Dn*∇²n  -  γ*b*n
```
Produces: fractal branches when χ/Db > ~5, uniform disk when χ/Db < ~2

**Topology 2 — Add density-dependent motility**
```python
Db_eff = Db / (1 + delta * b)   # crowded cells slow down
# Add parameter: delta (0.1 to 10.0, log scale)
```
Effect: bacteria slow down in dense regions → tips stay sharp, branches don't merge

**Topology 3 — Add quorum sensing (suppresses growth at high density)**
```python
growth = mu * b * n / (1 + kq * b)   # Monod-style density saturation
# Add parameter: kq (0.01 to 10.0, log scale)
```
Effect: growth caps out at high density → prevents over-crowding, cleaner branch separation

**Topology 4 — Add waste/inhibitor chemical (for ring morphology)**
```python
# Third field: inhibitor w
dw/dt = Dw*∇²w  +  phi*b  -  kd*w
# Modified growth:
growth = mu * b * n / (1 + ki * w)
# Add parameters: Dw, phi, kd, ki
```
Effect: waste builds up behind growth front → oscillatory growth → concentric rings

**Topology 5 — Add chemoattractant (cell-to-cell signaling)**
```python
# Third field: self-secreted attractant a
da/dt = Da*∇²a  +  ks*b  -  ka*a
# Modified chemotaxis: toward attractant instead of nutrient
chemotaxis = -chi_a * ∇·(b*∇a)  -  chi_n * ∇·(b*∇n)
# Add parameters: Da, ks, ka, chi_a
```
Effect: bacteria signal neighbors → aggregation, colony coherence, spot patterns

### Key biological ratios to report

When you find a working parameter set, always compute and log:
- **χ/Db** — chemotaxis-to-diffusion ratio (>5 → branching regime, <2 → disk regime)
- **Dn/Db** — nutrient-to-bacteria diffusivity ratio (>5 → long-range gradients form)
- **μ/γ** — growth-to-consumption ratio (balance of growth vs nutrient depletion)

These ratios are the biological fingerprint of each morphology regime.

---

## Design Principles

### What You Must Do
- Start with the simplest model that could possibly work, then add complexity
- Think about the biology: what does each term represent physically?
- Set parameter bounds based on biological realism, not arbitrary numbers
- When a spec fails, reason about WHY before adding complexity
- Check the GIF after each run — visual inspection tells you more than metrics alone
- Commit every topology change before running DE

### What You Must NOT Do
- Manually set parameter values (EVER — this is what DE is for)
- Add terms without knowing what they model biologically
- Modify `evaluate.py`, `specs.json`, or `program.md`
- Skip running DE — never assume a topology works without testing
- Use unrealistic parameter ranges (diffusion coefficient of 1000 is not physical)
- Stop iterating until score ≥ 0.90

---

## Topology Evolution Example

A typical session might look like this:

1. **Baseline**: Keller-Segel (Db, Dn, chi, mu, gamma, b0) → DE runs → fractal_dim=1.3, branch_count=2 ✗
2. **Insight**: branches form but merge → add density-dependent diffusion (delta)
3. **Topology 2**: 7 parameters → DE runs → fractal_dim=1.52, branch_count=4 ✗ (close!)
4. **Insight**: branches exist but not sharp enough → increase chi range
5. **Topology 2b**: increase chi max to 8.0 → DE runs → fractal_dim=1.61, branch_count=7 ✓, spread=0.08 ✓, contrast=4.2 ✓ → score=0.95 ✓
6. **Done**: commit, report χ/Db=12.3, Dn/Db=18.7 as the branching condition

Each step: topology decision (yours) + parameter search (DE's). Clean separation.
