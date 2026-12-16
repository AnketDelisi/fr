import React from 'react';
import { BlocMeta, PollRecord, PresidentialData } from '../types';
import { PollingChart } from './PollingChart';

interface PresidentialViewProps {
  data: PresidentialData;
  polls: PollRecord[];
  blocs: BlocMeta[];
}

export const PresidentialView: React.FC<PresidentialViewProps> = ({ data, polls, blocs }) => {
  const blocMap = Object.fromEntries(blocs.map((b) => [b.id, b]));
  const sortedR1 = [...data.r1_summary].sort((a, b) => b.prob_win - a.prob_win || b.median - a.median);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <PollingChart
        title="2027 Presidential Round 1 — Bayesian Latent Support"
        trajectory={data.trajectory}
        polls={polls}
        blocs={blocs}
      />

      <div className="grid-2">
        {/* Round 1 & Overall Win Probabilities */}
        <div className="card">
          <h3 style={{ margin: '0 0 4px', fontSize: 19 }}>Round 1 Forecast &amp; Élysée Odds</h3>
          <p style={{ margin: '0 0 14px', fontSize: 13, color: 'var(--text-subtle)' }}>
            Projected Round 1 vote share (90% CrI), probability of reaching Round 2, and winning Round 2.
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
          <h3 style={{ margin: '0 0 4px', fontSize: 19 }}>Key Round 2 Pairwise Matchups</h3>
          <p style={{ margin: '0 0 14px', fontSize: 13, color: 'var(--text-subtle)' }}>
            Simulated using bloc-to-bloc vote transfers (<em>report de voix</em>) &amp; Front Républicain uncertainty.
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
                      <span style={{ color: a?.color }}>{a?.short_name ?? m.bloc_a}</span> vs{' '}
                      <span style={{ color: b?.color }}>{b?.short_name ?? m.bloc_b}</span>
                    </span>
                    <span className="badge mono">
                      Matchup likelihood: {(m.prob_matchup * 100).toFixed(1)}%
                    </span>
                  </div>

                  {/* Diverging stacked bar */}
                  <div
                    style={{
                      display: 'flex',
                      height: 12,
                      borderRadius: 999,
                      overflow: 'hidden',
                      background: '#e2e8f0',
                    }}
                  >
                    <div
                      style={{
                        width: `${m.a_share_median * 100}%`,
                        background: a?.color ?? '#334155',
                      }}
                    />
                    <div
                      style={{
                        width: `${(1 - m.a_share_median) * 100}%`,
                        background: b?.color ?? '#94a3b8',
                      }}
                    />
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
                      {a?.short_name}: <strong>{aPct}%</strong> ({(m.prob_a_wins * 100).toFixed(0)}% win)
                    </span>
                    <span>
                      ({(m.prob_b_wins * 100).toFixed(0)}% win) <strong>{bPct}%</strong> :{b?.short_name}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
