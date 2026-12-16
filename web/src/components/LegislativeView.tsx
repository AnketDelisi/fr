import React, { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { BlocMeta, LegislativeData, PollRecord } from '../types';
import { FranceMap } from './FranceMap';
import { Hemicycle } from './Hemicycle';
import { PollingChart } from './PollingChart';

interface LegislativeViewProps {
  data: LegislativeData;
  polls: PollRecord[];
  blocs: BlocMeta[];
}

export const LegislativeView: React.FC<LegislativeViewProps> = ({ data, polls, blocs }) => {
  const sortedSeats = useMemo(
    () => [...data.seat_summary].sort((a, b) => b.median - a.median),
    [data.seat_summary]
  );
  const [selectedBloc, setSelectedBloc] = useState<string>(sortedSeats[0]?.bloc ?? 'RN');
  const [selectedPres, setSelectedPres] = useState<string>(
    data.conditional_by_president?.[0]?.president_bloc ?? 'CEN'
  );
  const [deptSearch, setDeptSearch] = useState('');

  const blocMeta = blocs.find((b) => b.id === selectedBloc);
  const histData = data.histograms[selectedBloc] ?? [];
  const activeCond = data.conditional_by_president?.find((c) => c.president_bloc === selectedPres);

  const filteredDepts = useMemo(() => {
    const q = deptSearch.trim().toLowerCase();
    if (!q) return data.departements.slice(0, 25);
    return data.departements.filter(
      (d) =>
        d.dept_name.toLowerCase().includes(q) ||
        d.dept_code.toLowerCase().includes(q) ||
        d.region.toLowerCase().includes(q)
    );
  }, [data.departements, deptSearch]);

  const r2 = data.round2_structure;
  const cohab = data.cohabitation_probabilities;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      {/* Hemicycle & Seat Table */}
      <div className="grid-2">
        <div className="card">
          <h3 style={{ margin: '0 0 4px', fontSize: 19 }}>
            Assemblée Nationale Projection (577 Seats)
          </h3>
          <p style={{ margin: '0 0 10px', fontSize: 13, color: 'var(--text-subtle)' }}>
            Jointly coupled with Presidential coattails, endogenous turnout, 12.5% inscrits threshold &amp; correlated désistements.
          </p>
          <Hemicycle seats={data.seat_summary} totalSeats={data.total_seats} />
        </div>

        <div className="card">
          <h3 style={{ margin: '0 0 4px', fontSize: 19 }}>Projected Seat Ranges &amp; Majorities</h3>
          <p style={{ margin: '0 0 14px', fontSize: 13, color: 'var(--text-subtle)' }}>
            Absolute majority requires <strong>{data.majority_threshold}</strong> seats.
          </p>
          <div style={{ overflowX: 'auto' }}>
            <table>
              <thead>
                <tr>
                  <th>Bloc</th>
                  <th>Median</th>
                  <th>90% CrI</th>
                  <th>≥ 289 Prob</th>
                  <th>Largest</th>
                </tr>
              </thead>
              <tbody>
                {sortedSeats.map((s) => (
                  <tr key={s.bloc}>
                    <td>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                        <span className="dot" style={{ background: s.color }} />
                        <span style={{ fontWeight: 600 }}>{s.short_name}</span>
                      </div>
                    </td>
                    <td className="mono" style={{ fontWeight: 700 }}>
                      {s.median}
                    </td>
                    <td className="mono" style={{ color: 'var(--text-muted)' }}>
                      {s.q05}–{s.q95}
                    </td>
                    <td className="mono">{(s.prob_abs_majority * 100).toFixed(1)}%</td>
                    <td className="mono">{(s.prob_rel_majority * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(3, 1fr)',
              gap: 8,
              marginTop: 14,
              padding: 12,
              borderRadius: 10,
              background: 'var(--surface-muted)',
              fontSize: 12,
            }}
          >
            <div>
              <div style={{ color: 'var(--text-subtle)' }}>R1 Wins</div>
              <div className="mono" style={{ fontWeight: 700, fontSize: 14 }}>{r2.avg_r1_outright_wins}</div>
            </div>
            <div>
              <div style={{ color: 'var(--text-subtle)' }}>Duels</div>
              <div className="mono" style={{ fontWeight: 700, fontSize: 14 }}>{r2.avg_duels}</div>
            </div>
            <div>
              <div style={{ color: 'var(--text-subtle)' }}>Triangulaires</div>
              <div className="mono" style={{ fontWeight: 700, fontSize: 14 }}>{r2.avg_triangulaires}</div>
            </div>
            <div>
              <div style={{ color: 'var(--text-subtle)' }}>Quad+</div>
              <div className="mono" style={{ fontWeight: 700, fontSize: 14 }}>{r2.avg_quadrangulaires}</div>
            </div>
            <div>
              <div style={{ color: 'var(--text-subtle)' }}>R1 Turnout</div>
              <div className="mono" style={{ fontWeight: 700, fontSize: 14 }}>
                {r2.mean_turnout_r1 !== undefined ? `${(r2.mean_turnout_r1 * 100).toFixed(1)}%` : '—'}
              </div>
            </div>
            <div>
              <div style={{ color: 'var(--text-subtle)' }}>Désistement Rate</div>
              <div className="mono" style={{ fontWeight: 700, fontSize: 14 }}>
                {r2.mean_desistement_rate !== undefined ? `${(r2.mean_desistement_rate * 100).toFixed(0)}%` : '—'}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Cohabitation & Conditional on Presidential Winner */}
      {cohab && data.conditional_by_president && (
        <div className="grid-2">
          <div className="card">
            <h3 style={{ margin: '0 0 4px', fontSize: 19 }}>Cohabitation &amp; Governance Odds</h3>
            <p style={{ margin: '0 0 14px', fontSize: 13, color: 'var(--text-subtle)' }}>
              Coupled simulation with Presidential <em>effet d&apos;entraînement</em> coattails (+
              <span className="mono">{data.mean_coattail_alr ?? 0.18}</span> log-odds boost).
            </p>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              {[
                { label: 'Aligned Parliamentary Majority (≥ 289)', val: cohab.aligned_majority, color: '#16a34a' },
                { label: 'Minority Government (No 289 Majority)', val: cohab.minority_government, color: '#f59e0b' },
                { label: 'Cohabitation (Opposition Control)', val: cohab.cohabitation, color: '#dc2626' },
              ].map((item) => (
                <div key={item.label} style={{ border: '1px solid var(--border)', borderRadius: 10, padding: '10px 14px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13.5, marginBottom: 6 }}>
                    <span style={{ fontWeight: 600 }}>{item.label}</span>
                    <strong className="mono">{(item.val * 100).toFixed(1)}%</strong>
                  </div>
                  <div style={{ height: 8, background: '#f1f5f9', borderRadius: 999, overflow: 'hidden' }}>
                    <div style={{ width: `${item.val * 100}%`, height: '100%', background: item.color }} />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 10 }}>
              <div>
                <h3 style={{ margin: 0, fontSize: 19 }}>Conditional on Élysée Winner</h3>
                <p style={{ margin: '2px 0 0', fontSize: 13, color: 'var(--text-subtle)' }}>
                  Explore June legislative seats given who wins the Presidency
                </p>
              </div>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                {data.conditional_by_president.map((c) => (
                  <button
                    key={c.president_bloc}
                    type="button"
                    className={`pill-toggle ${selectedPres === c.president_bloc ? '' : 'off'}`}
                    onClick={() => setSelectedPres(c.president_bloc)}
                  >
                    <span className="dot" style={{ background: c.color }} />
                    If {c.president_bloc} ({(c.win_prob * 100).toFixed(0)}%)
                  </button>
                ))}
              </div>
            </div>

            {activeCond && (
              <div>
                <div style={{ display: 'flex', gap: 10, marginBottom: 10, flexWrap: 'wrap' }}>
                  <span className="badge badge-pass mono">
                    Aligned ≥289: {(activeCond.prob_aligned_majority * 100).toFixed(1)}%
                  </span>
                  <span className="badge badge-warn mono">
                    Opposition ≥289 (Cohabitation): {(activeCond.prob_cohabitation * 100).toFixed(1)}%
                  </span>
                </div>
                <table>
                  <thead>
                    <tr>
                      <th>Bloc</th>
                      <th>Conditional Median</th>
                      <th>90% CrI</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[...activeCond.seats]
                      .sort((a, b) => b.median - a.median)
                      .filter((s) => s.q95 > 0)
                      .map((s) => (
                        <tr key={s.bloc}>
                          <td style={{ fontWeight: 600 }}>
                            <span className="dot" style={{ background: s.color, marginRight: 8 }} />
                            {s.short_name}
                          </td>
                          <td className="mono" style={{ fontWeight: 700 }}>{s.median}</td>
                          <td className="mono" style={{ color: 'var(--text-muted)' }}>
                            {s.q05}–{s.q95}
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Seat Histogram & Coalitions */}
      <div className="grid-2">
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap', marginBottom: 10 }}>
            <div>
              <h3 style={{ margin: 0, fontSize: 19 }}>Seat Distribution</h3>
              <p style={{ margin: '2px 0 0', fontSize: 13, color: 'var(--text-subtle)' }}>
                Posterior probability distribution vs 289-seat majority line
              </p>
            </div>
            <select
              value={selectedBloc}
              onChange={(e) => setSelectedBloc(e.target.value)}
              style={{
                padding: '6px 10px',
                borderRadius: 8,
                border: '1px solid var(--border)',
                fontSize: 13,
                fontWeight: 600,
              }}
            >
              {sortedSeats.map((s) => (
                <option key={s.bloc} value={s.bloc}>
                  {s.name} ({s.median})
                </option>
              ))}
            </select>
          </div>

          <div style={{ width: '100%', height: 240 }}>
            <ResponsiveContainer>
              <BarChart data={histData} margin={{ top: 10, right: 16, left: -12, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="seats" tick={{ fontSize: 12, fill: '#64748b' }} />
                <YAxis
                  tickFormatter={(v) => `${(Number(v) * 100).toFixed(0)}%`}
                  tick={{ fontSize: 12, fill: '#64748b' }}
                />
                <Tooltip
                  formatter={(v: unknown) => [`${(Number(v) * 100).toFixed(1)}%`, 'Probability']}
                  labelFormatter={(l) => `~${l} seats`}
                />
                <ReferenceLine x={289} stroke="#dc2626" strokeDasharray="4 4" />
                <Bar dataKey="prob" fill={blocMeta?.color ?? '#1d4ed8'} radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <h3 style={{ margin: '0 0 4px', fontSize: 19 }}>Coalition &amp; Governance Scenarios</h3>
          <p style={{ margin: '0 0 14px', fontSize: 13, color: 'var(--text-subtle)' }}>
            Combined seat projections for potential parliamentary alliances.
          </p>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            {data.coalitions.map((c) => (
              <div
                key={c.id}
                style={{
                  border: '1px solid var(--border)',
                  borderRadius: 10,
                  padding: '12px 14px',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                  <span style={{ fontWeight: 600, fontSize: 14 }}>{c.name}</span>
                  <span className="badge mono">{(c.prob_289 * 100).toFixed(1)}% prob</span>
                </div>
                <div className="mono" style={{ fontSize: 13, color: 'var(--text-muted)', marginTop: 4 }}>
                  {c.id === 'hung_parliament'
                    ? `Largest bloc median: ${c.median_seats} seats (${c.q05}–${c.q95})`
                    : `Median: ${c.median_seats} seats (90% CrI: ${c.q05}–${c.q95})`}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Interactive France Département Map */}
      <FranceMap
        departements={data.departements}
        blocs={blocs}
        onSelectDept={(name) => setDeptSearch(name)}
      />

      {/* Legislative Polling Trend */}
      <PollingChart
        title="2027 Legislative Round 1 — National Vote Share Trend"
        trajectory={data.trajectory}
        polls={polls}
        blocs={blocs}
      />

      {/* Département Explorer */}
      <div className="card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12, marginBottom: 14 }}>
          <div>
            <h3 style={{ margin: 0, fontSize: 19 }}>Département Breakdown (107 Territories)</h3>
            <p style={{ margin: '2px 0 0', fontSize: 13, color: 'var(--text-subtle)' }}>
              Expected seats per département aggregated from the 577-constituency simulation.
            </p>
          </div>
          <input
            type="search"
            value={deptSearch}
            onChange={(e) => setDeptSearch(e.target.value)}
            placeholder="Search département, code, or region..."
            style={{
              padding: '8px 12px',
              borderRadius: 8,
              border: '1px solid var(--border)',
              fontSize: 13.5,
              minWidth: 250,
            }}
          />
        </div>

        <div style={{ overflowX: 'auto' }}>
          <table>
            <thead>
              <tr>
                <th>Code</th>
                <th>Département</th>
                <th>Region</th>
                <th>Seats</th>
                <th>Leader</th>
                <th>RN</th>
                <th>Centre</th>
                <th>PS-Éco</th>
                <th>LFI</th>
                <th>LR</th>
              </tr>
            </thead>
            <tbody>
              {filteredDepts.map((d) => {
                const leadMeta = blocs.find((b) => b.id === d.leading_bloc);
                return (
                  <tr key={d.dept_code}>
                    <td className="mono" style={{ fontWeight: 600 }}>{d.dept_code}</td>
                    <td style={{ fontWeight: 600 }}>{d.dept_name}</td>
                    <td style={{ color: 'var(--text-muted)' }}>{d.region}</td>
                    <td className="mono">{d.total_seats}</td>
                    <td>
                      <span className="badge" style={{ color: '#fff', background: leadMeta?.color ?? '#475569' }}>
                        {leadMeta?.short_name ?? d.leading_bloc}
                      </span>
                    </td>
                    <td className="mono">{(d.expected_seats.RN ?? 0).toFixed(1)}</td>
                    <td className="mono">{(d.expected_seats.CEN ?? 0).toFixed(1)}</td>
                    <td className="mono">{(d.expected_seats.SOC_ECO ?? 0).toFixed(1)}</td>
                    <td className="mono">{(d.expected_seats.LFI ?? 0).toFixed(1)}</td>
                    <td className="mono">{(d.expected_seats.LR ?? 0).toFixed(1)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
