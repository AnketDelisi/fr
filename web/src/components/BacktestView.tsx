import React from 'react';
import { BacktestData, HistoryData } from '../types';

interface BacktestViewProps {
  backtest: BacktestData;
  history: HistoryData;
}

export const BacktestView: React.FC<BacktestViewProps> = ({ backtest, history }) => {
  const agg = backtest.aggregate;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      {/* LOEO Aggregate Scorecard */}
      <div className="card">
        <div style={{ marginBottom: 14 }}>
          <h3 style={{ margin: 0, fontSize: 20 }}>2007–2022 Leave-One-Election-Out (LOEO) Backtest</h3>
          <p style={{ margin: '2px 0 0', fontSize: 13, color: 'var(--text-subtle)' }}>
            {backtest.methodology}
          </p>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: 10, marginBottom: 18 }}>
          <div style={{ background: 'var(--surface-muted)', padding: '10px 12px', borderRadius: 8 }}>
            <div style={{ fontSize: 11, textTransform: 'uppercase', color: 'var(--text-subtle)', fontWeight: 600 }}>Mean RMSE</div>
            <div className="mono" style={{ fontSize: 20, fontWeight: 700, marginTop: 2 }}>{agg.mean_rmse_pp.toFixed(2)} pp</div>
          </div>
          <div style={{ background: 'var(--surface-muted)', padding: '10px 12px', borderRadius: 8 }}>
            <div style={{ fontSize: 11, textTransform: 'uppercase', color: 'var(--text-subtle)', fontWeight: 600 }}>Mean MAE</div>
            <div className="mono" style={{ fontSize: 20, fontWeight: 700, marginTop: 2 }}>{agg.mean_mae_pp.toFixed(2)} pp</div>
          </div>
          <div style={{ background: 'var(--surface-muted)', padding: '10px 12px', borderRadius: 8 }}>
            <div style={{ fontSize: 11, textTransform: 'uppercase', color: 'var(--text-subtle)', fontWeight: 600 }}>Top-2 Brier</div>
            <div className="mono" style={{ fontSize: 20, fontWeight: 700, marginTop: 2 }}>{agg.mean_brier_top2.toFixed(4)}</div>
          </div>
          <div style={{ background: 'var(--surface-muted)', padding: '10px 12px', borderRadius: 8 }}>
            <div style={{ fontSize: 11, textTransform: 'uppercase', color: 'var(--text-subtle)', fontWeight: 600 }}>Winner Brier</div>
            <div className="mono" style={{ fontSize: 20, fontWeight: 700, marginTop: 2 }}>{agg.mean_brier_winner.toFixed(4)}</div>
          </div>
          <div style={{ background: 'var(--surface-muted)', padding: '10px 12px', borderRadius: 8 }}>
            <div style={{ fontSize: 11, textTransform: 'uppercase', color: 'var(--text-subtle)', fontWeight: 600 }}>Mean CRPS</div>
            <div className="mono" style={{ fontSize: 20, fontWeight: 700, marginTop: 2 }}>{agg.mean_crps_pp.toFixed(2)} pp</div>
          </div>
          <div style={{ background: 'var(--surface-muted)', padding: '10px 12px', borderRadius: 8 }}>
            <div style={{ fontSize: 11, textTransform: 'uppercase', color: 'var(--text-subtle)', fontWeight: 600 }}>90% Coverage</div>
            <div className="mono" style={{ fontSize: 20, fontWeight: 700, marginTop: 2 }}>{(agg.mean_coverage_90 * 100).toFixed(1)}%</div>
          </div>
          <div style={{ background: 'var(--surface-muted)', padding: '10px 12px', borderRadius: 8 }}>
            <div style={{ fontSize: 11, textTransform: 'uppercase', color: 'var(--text-subtle)', fontWeight: 600 }}>Top-2 / Winner</div>
            <div className="mono" style={{ fontSize: 20, fontWeight: 700, marginTop: 2 }}>
              {agg.top2_exact_hits}/{agg.n_cycles} · {agg.r2_winner_hits}/{agg.n_cycles}
            </div>
          </div>
        </div>

        <div style={{ overflowX: 'auto' }}>
          <table>
            <thead>
              <tr>
                <th>Cycle</th>
                <th>Incumbent</th>
                <th>RMSE (pp)</th>
                <th>MAE (pp)</th>
                <th>Top-2 Brier</th>
                <th>Log-Loss</th>
                <th>CRPS (pp)</th>
                <th>90% Cov.</th>
                <th>Top-2 Match</th>
                <th>R2 Winner</th>
              </tr>
            </thead>
            <tbody>
              {backtest.cycles.map((c) => (
                <tr key={c.year}>
                  <td className="mono" style={{ fontWeight: 700 }}>{c.year}</td>
                  <td>{c.incumbent_bloc}</td>
                  <td className="mono">{c.rmse_pp.toFixed(2)}</td>
                  <td className="mono">{c.mae_pp.toFixed(2)}</td>
                  <td className="mono">{c.brier_top2.toFixed(4)}</td>
                  <td className="mono">{c.log_loss.toFixed(4)}</td>
                  <td className="mono">{c.crps_pp.toFixed(2)}</td>
                  <td className="mono">{(c.coverage_90 * 100).toFixed(0)}%</td>
                  <td>
                    <span className={`badge ${c.top2_exact_hit ? 'badge-pass' : ''}`}>
                      {c.top2_exact_hit ? 'Exact' : 'Miss'} ({c.actual_top2.join(' / ')})
                    </span>
                  </td>
                  <td>
                    <span className={`badge ${c.r2_winner_correct ? 'badge-pass' : ''}`}>
                      {c.r2_winner} ({Math.round(c.r2_winner_prob * 100)}%)
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Daily Forecast History ("What Moved the Model?") */}
      <div className="grid-2">
        <div className="card">
          <h3 style={{ margin: '0 0 4px', fontSize: 18 }}>Daily Forecast History</h3>
          <p style={{ margin: '0 0 12px', fontSize: 13, color: 'var(--text-subtle)' }}>
            Archived daily snapshots from the automated 19:00 CET GitHub Actions run ({history.n_snapshots} snapshot{history.n_snapshots === 1 ? '' : 's'} logged).
          </p>
          <div style={{ overflowX: 'auto' }}>
            <table>
              <thead>
                <tr>
                  <th>Date</th>
                  <th>Polls</th>
                  <th>Top Candidate</th>
                  <th>Win %</th>
                  <th>Cohab.</th>
                </tr>
              </thead>
              <tbody>
                {[...history.snapshots].reverse().slice(0, 14).map((s) => (
                  <tr key={s.date}>
                    <td className="mono">{s.date}</td>
                    <td className="mono">{s.n_polls_total}</td>
                    <td style={{ fontWeight: 600 }}>{s.top_candidate_name}</td>
                    <td className="mono">{(s.top_candidate_prob_win * 100).toFixed(1)}%</td>
                    <td className="mono">{(s.cohabitation_prob * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h3 style={{ margin: '0 0 4px', fontSize: 18 }}>Latest Polls Driving the Model</h3>
          <p style={{ margin: '0 0 12px', fontSize: 13, color: 'var(--text-subtle)' }}>
            Weighted by Commission des sondages <em>effectif utile</em> rather than headline sample size.
          </p>
          <div style={{ overflowX: 'auto' }}>
            <table>
              <thead>
                <tr>
                  <th>Date</th>
                  <th>Pollster</th>
                  <th>Type</th>
                  <th>Eff. N</th>
                  <th>Leader</th>
                </tr>
              </thead>
              <tbody>
                {history.latest_polls.map((p) => (
                  <tr key={p.poll_id}>
                    <td className="mono">{p.fieldwork_end}</td>
                    <td style={{ fontWeight: 600 }}>{p.pollster}</td>
                    <td style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                      {p.election.replace('presidential_', 'Pres ').replace('legislative_', 'Leg ').toUpperCase()}
                    </td>
                    <td className="mono">{p.effective_sample_size}</td>
                    <td className="mono" style={{ fontSize: 12 }}>{p.summary}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};
