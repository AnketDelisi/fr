import React from 'react';
import { BlocMeta, PollRecord, PresidentialData } from '../types';
import { CandidatePollingChart } from './CandidatePollingChart';
import { PollingChart } from './PollingChart';

interface PresidentialViewProps {
  data: PresidentialData;
  polls: PollRecord[];
  blocs: BlocMeta[];
}

const SCENARIO_LABELS: Record<string, string> = {
  philippe_lepen: 'Philippe (CEN) vs Le Pen (RN)',
  attal_bardella: 'Attal (CEN) vs Bardella (RN)',
  philippe_bardella: 'Philippe (CEN) vs Bardella (RN)',
  united_left_lepen: 'United Left vs Le Pen (RN)',
  baseline: 'Baseline Lineup',
};

export const PresidentialView: React.FC<PresidentialViewProps> = ({ data, polls, blocs }) => {
  const blocMap = Object.fromEntries(blocs.map((b) => [b.id, b]));
  const sortedR1 = [...data.r1_summary].sort((a, b) => b.prob_win - a.prob_win || b.median - a.median);
  const majorBlocs = ['LFI', 'SOC_ECO', 'CEN', 'LR', 'RN', 'REC'];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      {data.candidate_meta && data.candidate_trajectory && data.candidate_polls ? (
        <CandidatePollingChart
          title="2027 Presidential Round 1 — Candidate Polling & Luce Latent Trajectories"
          candidates={data.candidate_meta}
          trajectory={data.candidate_trajectory}
          polls={data.candidate_polls}
        />
      ) : (
        <PollingChart
          title="2027 Presidential Round 1 — Reverse Random Walk & Polling Nowcast"
          trajectory={data.trajectory}
          polls={polls}
          blocs={blocs}
        />
      )}

      <div className="grid-2">
        {/* Round 1 & Overall Win Probabilities */}
        <div className="card">
          <h3 style={{ margin: '0 0 4px', fontSize: 19 }}>Round 1 Forecast &amp; Élysée Odds</h3>
          <p style={{ margin: '0 0 14px', fontSize: 13, color: 'var(--text-subtle)' }}>
            Election Day R1 projection (fundamentals-anchored reverse RW) and jointly estimated Round 2 win odds.
          </p>
          <div style={{ overflowX: 'auto' }}>
            <table>
              <thead>
                <tr>
                  <th>Bloc</th>
                  <th>R1 Median</th>
                  <th>90% CrI</th>
                  <th>Top 2 (R2)</th>
                  <th>Win Élysée</th>
                </tr>
              </thead>
              <tbody>
                {sortedR1.map((row) => (
                  <tr key={row.bloc}>
                    <td>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                        <span className="dot" style={{ background: row.color }} />
                        <div>
                          <div style={{ fontWeight: 600 }}>{row.short_name}</div>
                          <div style={{ fontSize: 11.5, color: 'var(--text-subtle)' }}>{row.name}</div>
                        </div>
                      </div>
                    </td>
                    <td className="mono" style={{ fontWeight: 700 }}>
                      {(row.median * 100).toFixed(1)}%
                    </td>
                    <td className="mono" style={{ color: 'var(--text-muted)' }}>
                      {(row.q05 * 100).toFixed(1)}–{(row.q95 * 100).toFixed(1)}%
                    </td>
                    <td className="mono">{(row.prob_r2 * 100).toFixed(1)}%</td>
                    <td className="mono" style={{ fontWeight: 700 }}>
                      {(row.prob_win * 100).toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Round 2 Pairwise Matchups */}
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 4 }}>
            <h3 style={{ margin: 0, fontSize: 19 }}>Jointly Estimated Round 2 Matchups</h3>
            {data.transfer_summary?.jointly_estimated && (
              <span className="badge badge-pass">R1+R2 Joint Fit ({data.n_r2_polls ?? 0} R2 polls)</span>
            )}
          </div>
          <p style={{ margin: '0 0 14px', fontSize: 13, color: 'var(--text-subtle)' }}>
            Posterior <em>report de voix</em> calibrated directly on Round 2 polls (Front Républicain lift{' '}
            <strong className="mono">{data.transfer_summary?.fr_strength_mean.toFixed(3)}</strong>).
          </p>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            {data.r2_matchups.slice(0, 6).map((m) => {
              const a = blocMap[m.bloc_a];
              const b = blocMap[m.bloc_b];
              const aPct = (m.a_share_median * 100).toFixed(1);
              const bPct = ((1 - m.a_share_median) * 100).toFixed(1);
              return (
                <div
                  key={`${m.bloc_a}-${m.bloc_b}`}
                  style={{
                    border: '1px solid var(--border)',
                    borderRadius: 10,
                    padding: '12px 14px',
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      fontSize: 13,
                      marginBottom: 8,
                    }}
                  >
                    <span style={{ fontWeight: 600 }}>
                      <span style={{ color: a?.color }}>{m.candidate_a ?? a?.short_name ?? m.bloc_a}</span> vs{' '}
                      <span style={{ color: b?.color }}>{m.candidate_b ?? b?.short_name ?? m.bloc_b}</span>
                    </span>
                    <span className="badge mono">
                      Matchup {(m.prob_matchup * 100).toFixed(1)}%
                      {m.n_r2_polls ? ` · ${m.n_r2_polls} R2 polls` : ''}
                    </span>
                  </div>

                  <div
                    style={{
                      display: 'flex',
                      height: 12,
                      borderRadius: 999,
                      overflow: 'hidden',
                      background: '#e2e8f0',
                    }}
                  >
                    <div style={{ width: `${m.a_share_median * 100}%`, background: a?.color ?? '#334155' }} />
                    <div style={{ width: `${(1 - m.a_share_median) * 100}%`, background: b?.color ?? '#94a3b8' }} />
                  </div>

                  <div
                    className="mono"
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      fontSize: 12.5,
                      marginTop: 6,
                      color: 'var(--text-muted)',
                    }}
                  >
                    <span>
                      {m.candidate_a?.split(' ').slice(-1)[0] ?? a?.short_name}: <strong>{aPct}%</strong> ({(m.prob_a_wins * 100).toFixed(0)}% win)
                    </span>
                    <span>
                      ({(m.prob_b_wins * 100).toFixed(0)}% win) <strong>{bPct}%</strong> :{m.candidate_b?.split(' ').slice(-1)[0] ?? b?.short_name}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Phase 2: Fundamentals Decomposition & Candidate Scenario Effects */}
      <div className="grid-2">
        {data.fundamentals && (
          <div className="card">
            <h3 style={{ margin: '0 0 4px', fontSize: 19 }}>Fundamentals vs Polling Nowcast</h3>
            <p style={{ margin: '0 0 14px', fontSize: 13, color: 'var(--text-subtle)' }}>
              Macro fundamentals anchor Election Day via the reverse random walk (approval gap{' '}
              <span className="mono">{data.fundamentals.breakdown.approval_gap_pp} pp</span>, GDP gap{' '}
              <span className="mono">{data.fundamentals.breakdown.gdp_gap_pp} pp</span>, two-term penalty{' '}
              <span className="mono">{data.fundamentals.breakdown.two_term_fatigue_alr}</span>).
            </p>
            <table>
              <thead>
                <tr>
                  <th>Bloc</th>
                  <th>Fundamentals Prior</th>
                  <th>Current Nowcast</th>
                  <th>Election Day</th>
                </tr>
              </thead>
              <tbody>
                {sortedR1.slice(0, 6).map((r) => {
                  const fShare = data.fundamentals?.shares[r.bloc] ?? 0;
                  const nowShare = data.latest_latent.blocs[r.bloc]?.median ?? r.median;
                  return (
                    <tr key={r.bloc}>
                      <td style={{ fontWeight: 600 }}>
                        <span className="dot" style={{ background: r.color, marginRight: 8 }} />
                        {r.short_name}
                      </td>
                      <td className="mono">{(fShare * 100).toFixed(1)}%</td>
                      <td className="mono">{(nowShare * 100).toFixed(1)}%</td>
                      <td className="mono" style={{ fontWeight: 700 }}>{(r.median * 100).toFixed(1)}%</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        {data.scenario_effects && data.scenario_effects.length > 0 && (
          <div className="card">
            <h3 style={{ margin: '0 0 4px', fontSize: 19 }}>Candidate Scenario &amp; Covariance Effects</h3>
            <p style={{ margin: '0 0 14px', fontSize: 13, color: 'var(--text-subtle)' }}>
              Hierarchical candidate-within-bloc shifts (pp) relative to consensus, plus top LKJ cross-bloc correlations.
            </p>
            <div style={{ overflowX: 'auto' }}>
              <table>
                <thead>
                  <tr>
                    <th>Lineup Scenario</th>
                    {majorBlocs.map((b) => (
                      <th key={b}>{blocMap[b]?.short_name ?? b}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {data.scenario_effects.map((s) => (
                    <tr key={s.scenario}>
                      <td style={{ fontWeight: 600, fontSize: 12.5 }}>
                        {SCENARIO_LABELS[s.scenario] ?? s.scenario} ({s.n_polls})
                      </td>
                      {majorBlocs.map((b) => {
                        const val = s.effects_pp[b] ?? 0;
                        const color = val > 0.25 ? '#1d4ed8' : val < -0.25 ? '#dc2626' : '#64748b';
                        return (
                          <td key={b} className="mono" style={{ color, fontWeight: Math.abs(val) > 0.25 ? 700 : 400 }}>
                            {val >= 0 ? '+' : ''}
                            {val.toFixed(1)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {data.cross_bloc_correlations && data.cross_bloc_correlations.length > 0 && (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 12 }}>
                {data.cross_bloc_correlations.slice(0, 5).map((c) => (
                  <span key={`${c.bloc_a}-${c.bloc_b}`} className="badge mono">
                    {blocMap[c.bloc_a]?.short_name ?? c.bloc_a} ↔ {blocMap[c.bloc_b]?.short_name ?? c.bloc_b}:{' '}
                    {c.corr >= 0 ? '+' : ''}
                    {c.corr.toFixed(2)}
                  </span>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
