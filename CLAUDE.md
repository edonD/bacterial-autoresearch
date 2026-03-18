# Bacterial Colony Autoresearch

Read `program.md` completely before doing anything. That is your bible.

## Quick Start
1. Read `program.md` — understand the biology and the loop
2. Read `specs.json` — know what colony morphology you're targeting
3. Read `model.py` — understand the current PDE model topology
4. Read `parameters.csv` — understand what DE is sweeping
5. Run `python3 evaluate.py --quick` for a fast baseline
6. Begin the experiment loop

## Key Commands
```bash
# Quick sanity check (30 generations, fast)
python3 evaluate.py --quick 2>&1 | tee run.log

# Full DE run (300 generations, all 16 CPUs)
python3 evaluate.py 2>&1 | tee run.log

# Limit CPU usage
python3 evaluate.py --workers 8 2>&1 | tee run.log
```

## Output Files
- `best_parameters.json` — best parameters found by DE
- `results.tsv` — experiment history
- `plots/colony_hero.png` — hero visualization (bacteria + nutrients + scorecard)
- `plots/colony_growth.gif` — animated colony growth
- `plots/colony_3d.png` — 3D density surface
- `plots/colony_analysis.png` — radial profile + growth curve

## Rules
- Modify ONLY `model.py` and `parameters.csv`
- NEVER edit `evaluate.py`, `specs.json`, or `program.md`
- NEVER set parameter values yourself — define ranges, let DE optimize
- ALWAYS run `evaluate.py` after changing the model
- ALWAYS commit topology changes before running
- Work on `dev` branch — never commit directly to main
- NEVER stop iterating
