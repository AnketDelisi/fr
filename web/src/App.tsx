import React, { useEffect, useState } from 'react';
import { Building2, History, Info, Landmark, Scale, Sliders, Users } from 'lucide-react';
import {
  BacktestData,
  CandidatesData,
  HistoryData,
  HouseEffectsData,
  LegislativeData,
  PollsData,
  PresidentialData,
  SimulatorData,
  SummaryData,
} from './types';
import { PresidentialView } from './components/PresidentialView';
import { CandidatesView } from './components/CandidatesView';
import { WhatIfSimulator } from './components/WhatIfSimulator';
import { LegislativeView } from './components/LegislativeView';
import { HouseEffectsView } from './components/HouseEffectsView';
import { BacktestView } from './components/BacktestView';
import { MethodologyView } from './components/MethodologyView';

type TabId = 'presidential' | 'candidates' | 'simulator' | 'legislative' | 'house_effects' | 'backtest' | 'methodology';

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabId>('presidential');
  const [summary, setSummary] = useState<SummaryData | null>(null);
  const [presidential, setPresidential] = useState<PresidentialData | null>(null);
  const [candidates, setCandidates] = useState<CandidatesData | null>(null);
  const [simulator, setSimulator] = useState<SimulatorData | null>(null);
  const [legislative, setLegislative] = useState<LegislativeData | null>(null);
  const [houseEffects, setHouseEffects] = useState<HouseEffectsData | null>(null);
  const [polls, setPolls] = useState<PollsData | null>(null);
  const [backtest, setBacktest] = useState<BacktestData | null>(null);
  const [history, setHistory] = useState<HistoryData | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function loadAll() {
      try {
        const [sRes, pRes, cRes, simRes, lRes, hRes, pollsRes, btRes, histRes] = await Promise.all([
          fetch('./data/summary.json'),
          fetch('./data/presidential.json'),
          fetch('./data/candidates.json'),
          fetch('./data/simulator.json'),
          fetch('./data/legislative.json'),
          fetch('./data/house_effects.json'),
          fetch('./data/polls.json'),
          fetch('./data/backtest.json'),
          fetch('./data/history.json'),
        ]);
        if (!sRes.ok || !pRes.ok || !cRes.ok || !simRes.ok || !lRes.ok || !hRes.ok || !pollsRes.ok || !btRes.ok || !histRes.ok) {
          throw new Error('Forecast JSON artifacts not found. Run python -m model.pipeline first.');
        }
        const [s, p, c, sim, l, h, pl, bt, hist] = await Promise.all([
          sRes.json(),
          pRes.json(),
          cRes.json(),
          simRes.json(),
          lRes.json(),
          hRes.json(),
          pollsRes.json(),
          btRes.json(),
          histRes.json(),
        ]);
        if (!cancelled) {
          setSummary(s);
          setPresidential(p);
          setCandidates(c);
          setSimulator(sim);
          setLegislative(l);
          setHouseEffects(h);
          setPolls(pl);
          setBacktest(bt);
          setHistory(hist);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load forecast data.');
        }
      }
    }
    loadAll();
    return () => {
      cancelled = true;
    };
  }, []);

  if (error) {
    return (
      <div>
        <div className="tricolor-bar" />
        <div className="container" style={{ paddingTop: 48 }}>
          <div className="card" style={{ borderColor: '#fecaca', background: '#fef2f2' }}>
            <h2 style={{ marginTop: 0, color: '#991b1b' }}>Unable to Load Forecast Data</h2>
            <p style={{ color: '#7f1d1d' }}>{error}</p>
          </div>
        </div>
      </div>
    );
  }

  if (!summary || !presidential || !candidates || !simulator || !legislative || !houseEffects || !polls || !backtest || !history) {
    return (
      <div>
        <div className="tricolor-bar" />
        <div className="container" style={{ paddingTop: 64, textAlign: 'center', color: 'var(--text-subtle)' }}>
          Loading France 2027 Bayesian Forecast...
        </div>
      </div>
    );
  }

  const presFav = summary.headline.presidential_favorite;
  const legTop = summary.headline.legislative_largest_bloc;

  return (
    <div style={{ minHeight: '100vh', paddingBottom: 56 }}>
      <div className="tricolor-bar" />

      <header
        style={{
          background: '#fff',
          borderBottom: '1px solid var(--border)',
          padding: '22px 0 18px',
          marginBottom: 22,
        }}
      >
        <div className="container">
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'flex-start',
              flexWrap: 'wrap',
              gap: 12,
            }}
          >
            <div>
              <div style={{ fontSize: 12, fontWeight: 700, letterSpacing: '0.08em', textTransform: 'uppercase', color: '#1d4ed8' }}>
                PyMC Bayesian State-Space Forecast
              </div>
              <h1 style={{ margin: '4px 0 4px', fontSize: 32, lineHeight: 1.15 }}>
                France 2027 Presidential &amp; Legislative Model
              </h1>
              <p style={{ margin: 0, fontSize: 14, color: 'var(--text-muted)' }}>
                House-effect adjusted polling aggregation · Round 2 vote-transfer simulation · 577-constituency Assemblée projection
              </p>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: 6 }}>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', justifyContent: 'flex-end' }}>
                <span className={`badge ${summary.data_provenance?.n_live_polls ? 'badge-pass' : ''}`}>
                  {summary.data_provenance?.n_live_polls
                    ? `${summary.data_provenance.n_live_polls} Live Polls (EN+FR)`
                    : `${summary.headline.total_polls_used} Polls`}
                </span>
                <span className="badge">
                  {summary.data_provenance?.ei_commune_calibrated
                    ? `${summary.data_provenance.ei_n_communes?.toLocaleString()}-Commune EI`
                    : 'EI Calibrated'}
                </span>
                <span className="badge">
                  {summary.data_provenance?.constituencies_source === 'datagouv_official_2024'
                    ? summary.data_provenance?.incumbents_source === 'datagouv_official_2024_r2'
                      ? '2024 R1+R2 Incumbents'
                      : 'data.gouv.fr 577 Seats'
                    : '577 Seats'}
                </span>
                {summary.data_provenance?.effectif_utile_weighted && (
                  <span className="badge">Effectif Utile</span>
                )}
              </div>
              <span style={{ fontSize: 12, color: 'var(--text-subtle)' }}>
                {summary.model_version ?? 'v3'} · Updated{' '}
                {new Date(summary.generated_at).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })}
              </span>
            </div>
          </div>

          {/* Headline KPI cards */}
          <div className="grid-3" style={{ marginTop: 18 }}>
            <div className="card" style={{ padding: 16 }}>
              <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-subtle)', textTransform: 'uppercase' }}>
                Presidential Favorite
              </div>
              <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', marginTop: 6 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <span className="dot" style={{ background: presFav.color, width: 11, height: 11 }} />
                  <span style={{ fontSize: 20, fontWeight: 700 }}>{presFav.name}</span>
                </div>
                <span className="mono" style={{ fontSize: 22, fontWeight: 700, color: presFav.color }}>
                  {(presFav.prob_win * 100).toFixed(0)}%
                </span>
              </div>
              <div style={{ fontSize: 12.5, color: 'var(--text-muted)', marginTop: 4 }}>
                R1 median {(presFav.r1_median * 100).toFixed(1)}% · Élysée win probability
              </div>
            </div>

            <div className="card" style={{ padding: 16 }}>
              <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-subtle)', textTransform: 'uppercase' }}>
                Largest Assemblée Bloc
              </div>
              <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', marginTop: 6 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <span className="dot" style={{ background: legTop.color, width: 11, height: 11 }} />
                  <span style={{ fontSize: 20, fontWeight: 700 }}>{legTop.name}</span>
                </div>
                <span className="mono" style={{ fontSize: 22, fontWeight: 700, color: legTop.color }}>
                  {legTop.median_seats}
                </span>
              </div>
              <div style={{ fontSize: 12.5, color: 'var(--text-muted)', marginTop: 4 }}>
                90% CrI: {legTop.q05}–{legTop.q95} seats · {(legTop.prob_289 * 100).toFixed(1)}% prob of ≥ 289
              </div>
            </div>

            <div className="card" style={{ padding: 16 }}>
              <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-subtle)', textTransform: 'uppercase' }}>
                Hung Parliament Likelihood
              </div>
              <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', marginTop: 6 }}>
                <span style={{ fontSize: 20, fontWeight: 700 }}>No Single-Bloc 289</span>
                <span className="mono" style={{ fontSize: 22, fontWeight: 700, color: '#0f172a' }}>
                  {(summary.headline.prob_hung_parliament * 100).toFixed(0)}%
                </span>
              </div>
              <div style={{ fontSize: 12.5, color: 'var(--text-muted)', marginTop: 4 }}>
                Probability no individual bloc reaches 289 seats outright
              </div>
            </div>
          </div>
        </div>
      </header>

      <main className="container">
        <nav className="tab-nav" aria-label="Forecast views">
          <button
            type="button"
            className={`tab-btn ${tab === 'presidential' ? 'active' : ''}`}
            onClick={() => setTab('presidential')}
          >
            <Landmark size={16} /> Presidential (R1 &amp; R2)
          </button>
          <button
            type="button"
            className={`tab-btn ${tab === 'candidates' ? 'active' : ''}`}
            onClick={() => setTab('candidates')}
          >
            <Users size={16} /> Candidates ({candidates.n_candidates})
          </button>
          <button
            type="button"
            className={`tab-btn ${tab === 'simulator' ? 'active' : ''}`}
            onClick={() => setTab('simulator')}
          >
            <Sliders size={16} /> What-If Simulator
          </button>
          <button
            type="button"
            className={`tab-btn ${tab === 'legislative' ? 'active' : ''}`}
            onClick={() => setTab('legislative')}
          >
            <Building2 size={16} /> Legislative (577 Seats)
          </button>
          <button
            type="button"
            className={`tab-btn ${tab === 'house_effects' ? 'active' : ''}`}
            onClick={() => setTab('house_effects')}
          >
            <Scale size={16} /> Pollster Bias (House Effects)
          </button>
          <button
            type="button"
            className={`tab-btn ${tab === 'backtest' ? 'active' : ''}`}
            onClick={() => setTab('backtest')}
          >
            <History size={16} /> Backtest &amp; History
          </button>
          <button
            type="button"
            className={`tab-btn ${tab === 'methodology' ? 'active' : ''}`}
            onClick={() => setTab('methodology')}
          >
            <Info size={16} /> Methodology &amp; Diagnostics
          </button>
        </nav>

        {tab === 'presidential' && (
          <PresidentialView
            data={presidential}
            polls={polls.presidential_r1}
            blocs={summary.blocs}
          />
        )}
        {tab === 'candidates' && (
          <CandidatesView data={candidates} blocs={summary.blocs} simulator={simulator} />
        )}
        {tab === 'simulator' && (
          <WhatIfSimulator simData={simulator} />
        )}
        {tab === 'legislative' && (
          <LegislativeView
            data={legislative}
            polls={polls.legislative_r1}
            blocs={summary.blocs}
          />
        )}
        {tab === 'house_effects' && (
          <HouseEffectsView
            houseData={houseEffects}
            pollsData={polls}
            blocs={summary.blocs}
          />
        )}
        {tab === 'backtest' && (
          <BacktestView backtest={backtest} history={history} />
        )}
        {tab === 'methodology' && (
          <MethodologyView summary={summary} houseData={houseEffects} legislative={legislative} />
        )}
      </main>
    </div>
  );
};
