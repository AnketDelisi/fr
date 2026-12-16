# France 2027 Electoral Forecast — Presidential & Legislative Bayesian Model

A full Bayesian state-space forecasting engine (PyMC + ArviZ + Nutpie) paired with a static React/TypeScript dashboard designed for **GitHub Pages**.

## Architecture

1. **Data Ingestion (`model/ingest/`)**
   - `schema.py`: Validates polls, normalizes French pollster aliases (`Ifop-Fiducial` → `Ifop`), enforces simplex shares, and deduplicates overlapping polls.
   - `wikipedia.py`: Scrapes 2027 French Presidential & Legislative polling tables from Wikipedia (with graceful offline fallback).
   - `datagouv.py`: Integrates official Ministère de l'Intérieur 2024 legislative results (`data.gouv.fr`) and a complete 577-constituency reference dataset covering all 107 French electoral territories.
   - `loader.py`: Merges bundled seed polls (`data/reference/seed_polls_2027.csv`), live Wikipedia tables (`--fetch`), and custom CSV files dropped into `data/manual/`.

2. **Bayesian State-Space Model (`model/bayesian/`)**
   - `state_space.py`: Weekly non-centered Gaussian random walk in Additive Log-Ratio (ALR) simplex coordinates, `ZeroSumNormal` pollster house effects, pollster-specific non-sampling variance ($\tau$), and a `StudentT(nu=7)` likelihood.
   - `presidential.py`: Simulates Round 1 rankings and Round 2 *report de voix* (vote transfers) with *Front Républicain* uncertainty.
   - `legislative.py`: Simulates all **577 constituencies** under exact French two-round rules (50%+ & ≥25% *inscrits* for R1 outright win; top 2 + ≥12.5% *inscrits* qualification for R2; tactical *désistements* in *triangulaires* involving RN/REC).
   - `diagnostics.py`: ArviZ $\hat{R}$, bulk/tail ESS, and divergence monitoring.

3. **Static Dashboard (`web/`)**
   - Built with Vite + React + TypeScript + Recharts (`base: './'` for zero-config GitHub Pages subpath hosting).
   - Interactive 577-seat Assemblée Nationale hemicycle SVG, Round 1 Bayesian trend chart with raw/adjusted poll toggle, Round 2 matchup cards, pollster bias forest plot, département explorer, and MCMC diagnostics.

## Quick Start

### 1. Run the Python Forecast Pipeline

```bash
# Activate virtual environment
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS / Linux

# Fast mode (uses bundled + manual polls)
python -m model.pipeline --mode fast

# Full mode + live Wikipedia/data.gouv.fr fetch
python -m model.pipeline --mode full --fetch
```

### 2. Add Custom Polls via CSV

Drop any `.csv` file into `data/manual/` following `data/manual/README.md`, then re-run `python -m model.pipeline`.

### 3. Run Tests

```bash
pytest -v
```

### 4. Build & Preview the Static Dashboard Locally

```bash
cd web
npm install
npm run build
npm run preview
```

## Deploying to GitHub Pages

1. Push this repository to GitHub (default branch `main`).
2. In GitHub repo **Settings → Pages**, set **Source** to **GitHub Actions**.
3. Run `.github/workflows/deploy.yml` (or push any change to `web/`).
4. Optional: trigger `.github/workflows/update-forecast.yml` manually or on its weekly Monday cron to refresh `web/public/data/*.json` with live polling data and automatically redeploy.
