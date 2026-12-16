# France 2027 Electoral Forecast — Presidential & Legislative Bayesian Model

A full Bayesian state-space forecasting engine (PyMC + ArviZ + Nutpie) paired with a static React/TypeScript dashboard hosted on **GitHub Pages**: <https://anketdelisi.github.io/fr/>

## Architecture (v2)

1. **Data Ingestion (`model/ingest/`)**
   - `schema.py`: Validates R1 & R2 polls, normalizes French pollster aliases (`Ifop-Fiducial` → `Ifop`), preserves `scenario` & `mode` (`online`, `cati`, `likely_voter`), enforces simplex shares, and deduplicates overlapping polls.
   - `wikipedia.py`: Scrapes 2027 French Presidential & Legislative polling tables from Wikipedia (with graceful offline fallback).
   - `datagouv.py`: Integrates official Ministère de l'Intérieur 2024 legislative results (`data.gouv.fr`) and a complete 577-constituency reference dataset covering all 107 French electoral territories.
   - `loader.py`: Merges bundled seed polls (`data/reference/seed_polls_2027.csv`), live Wikipedia tables (`--fetch`), and custom CSV files dropped into `data/manual/`.

2. **Phase 2: Advanced Bayesian State-Space Model (`model/bayesian/`)**
   - `fundamentals.py`: Structural Election Day prior from French macro indicators (CPI inflation, unemployment, GDP growth, executive approval, and two-term fatigue).
   - `state_space.py`: Bi-weekly correlated multivariate random walk on the ALR simplex (`LKJCholeskyCov`), anchored to Election Day fundamentals, with hierarchical pollster house effects (partially pooled with 2017/2022/2024 empirical priors), candidate-within-bloc scenario effects, methodology/mode effects, `tau_pollster` overdispersion, joint R1+R2 head-to-head likelihood, and multivariate Student-t ($\nu=5$) national polling error.
   - `presidential.py`: Simulates Round 1 rankings and Round 2 *report de voix* matchups using the jointly estimated R2 transfer posterior.
   - `diagnostics.py`: ArviZ $\hat{R}$, bulk/tail ESS, and divergence monitoring.

3. **Phase 3 & 4: Coupled 577-Seat Legislative & Dynamic MRP**
   - `transfers.py` & `data/reference/r2_transfers_ei.json`: Ecological-inference bloc-to-bloc R2 transfer matrices and abstention rates (separately for anti-RN duels, general duels, and *triangulaires*).
   - `legislative.py`: Endogenous constituency turnout driving the 12.5% *inscrits* qualification threshold, plus a national coalition-pact latent variable producing correlated *désistements* across all 577 seats.
   - `joint.py`: Couples Presidential R2 winners → Legislative coattails (*effet d'entraînement*) inside the same posterior draws to compute conditional seat forecasts and cohabitation probabilities.
   - `mrp.py`: Optional Dynamic MRP blending INSEE constituency demographic profiles (`data/reference/insee_demographics_577.json`) with 2024 constituency residuals when crosstab CSVs are present in `data/manual/`.

4. **Static Dashboard (`web/`)**
   - Built with Vite + React + TypeScript + Recharts (`base: './'`).
   - Interactive 577-seat Assemblée Nationale hemicycle SVG, Round 1 Bayesian trend chart, Fundamentals vs Nowcast decomposition, Candidate Scenario comparison, Conditional-on-President legislative explorer, Cohabitation odds, Pollster Bias forest plot, and MCMC diagnostics.

## Quick Start

```bash
# Activate virtual environment
.venv\Scripts\activate   # Windows

# Run full v2 Bayesian pipeline
python -m model.pipeline --mode full

# Include live Wikipedia/data.gouv.fr fetch
python -m model.pipeline --mode full --fetch

# Run all automated tests
pytest -v

# Build dashboard
cd web && npm install && npm run build
```
