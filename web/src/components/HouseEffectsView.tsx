import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { BlocMeta, HouseEffectsData, PollsData } from '../types';

interface HouseEffectsViewProps {
  houseData: HouseEffectsData;
  pollsData: PollsData;
  blocs: BlocMeta[];
}

export const HouseEffectsView: React.FC<HouseEffectsViewProps> = ({
  houseData,
  pollsData,
  blocs,
}) => {
  const [electionKey, setElectionKey] = useState<'presidential' | 'legislative'>('presidential');
  const [selectedBloc, setSelectedBloc] = useState<string>('RN');

  const activeEffects = houseData[electionKey].house_effects;
  const activePolls =
    electionKey === 'presidential' ? pollsData.presidential_r1 : pollsData.legislative_r1;

  const chartRows = activeEffects.map((p) => {
    const eff = p.effects[selectedBloc] ?? { mean_pp: 0, q05_pp: 0, q95_pp: 0 };
    return {
      pollster: p.pollster,
      mean_pp: eff.mean_pp,
      q05_pp: eff.q05_pp,
      q95_pp: eff.q95_pp,
      n_polls: p.n_polls,
      tau_pp: p.tau_mean_pp,
    };
  });

  const majorBlocs = blocs.filter((b) => ['LFI', 'SOC_ECO', 'CEN', 'LR', 'RN', 'REC'].includes(b.id));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <div className="card">
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: 12,
            marginBottom: 16,
          }}
        >
          <div>
            <h3 style={{ margin: 0, fontSize: 19 }}>Pollster House Effects (Bias Adjustment)</h3>
            <p style={{ margin: '2px 0 0', fontSize: 13, color: 'var(--text-subtle)' }}>
              Zero-sum Bayesian estimate of each institute&apos;s systematic lean in percentage points (pp).
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button
              type="button"
              className={`pill-toggle ${electionKey === 'presidential' ? '' : 'off'}`}
              onClick={() => setElectionKey('presidential')}
            >
              Presidential R1
            </button>
            <button
              type="button"
              className={`pill-toggle ${electionKey === 'legislative' ? '' : 'off'}`}
              onClick={() => setElectionKey('legislative')}
            >
              Legislative R1
            </button>
          </div>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 14 }}>
          {majorBlocs.map((b) => (
            <button
              key={b.id}
              type="button"
              className={`pill-toggle ${selectedBloc === b.id ? '' : 'off'}`}
              onClick={() => setSelectedBloc(b.id)}
            >
              <span className="dot" style={{ background: b.color }} />
              {b.short_name}
            </button>
          ))}
        </div>

        <div style={{ width: '100%', height: 290 }}>
          <ResponsiveContainer>
            <BarChart
              data={chartRows}
              layout="vertical"
              margin={{ top: 5, right: 24, left: 40, bottom: 5 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                type="number"
                domain={[-3, 3]}
                unit=" pp"
                tick={{ fontSize: 12, fill: '#64748b' }}
              />
              <YAxis
                type="category"
                dataKey="pollster"
                width={125}
                tick={{ fontSize: 12.5, fill: '#0f172a', fontWeight: 500 }}
              />
              <ReferenceLine x={0} stroke="#0f172a" strokeWidth={1.5} />
              <Tooltip
                formatter={(v: unknown) => [`${Number(v) >= 0 ? '+' : ''}${Number(v).toFixed(2)} pp`, 'House Effect']}
              />
              <Bar dataKey="mean_pp" radius={[4, 4, 4, 4]}>
                {chartRows.map((entry) => (
                  <Cell
                    key={entry.pollster}
                    fill={entry.mean_pp >= 0 ? '#1d4ed8' : '#dc2626'}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Full Matrix Table */}
      <div className="card">
        <h3 style={{ margin: '0 0 4px', fontSize: 19 }}>
          House Effect Matrix &amp; Non-Sampling Volatility (τ)
        </h3>
        <p style={{ margin: '0 0 14px', fontSize: 13, color: 'var(--text-subtle)' }}>
          Positive values indicate the pollster reads higher than the industry consensus; negative values indicate lower.
        </p>
        <div style={{ overflowX: 'auto' }}>
          <table>
            <thead>
              <tr>
                <th>Pollster</th>
                <th>Polls</th>
                <th>Extra SD (τ)</th>
                {majorBlocs.map((b) => (
                  <th key={b.id}>{b.short_name}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {activeEffects.map((p) => (
                <tr key={p.pollster}>
                  <td style={{ fontWeight: 600 }}>{p.pollster}</td>
                  <td className="mono">{p.n_polls}</td>
                  <td className="mono">{p.tau_mean_pp.toFixed(2)} pp</td>
                  {majorBlocs.map((b) => {
                    const val = p.effects[b.id]?.mean_pp ?? 0;
                    const color = val > 0.35 ? '#1d4ed8' : val < -0.35 ? '#dc2626' : '#475569';
                    return (
                      <td key={b.id} className="mono" style={{ color, fontWeight: Math.abs(val) > 0.35 ? 700 : 400 }}>
                        {val >= 0 ? '+' : ''}
                        {val.toFixed(2)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Raw vs Adjusted Recent Polls */}
      <div className="card">
        <h3 style={{ margin: '0 0 4px', fontSize: 19 }}>
          Recent Polls — Raw vs Bias-Adjusted ({activePolls.length} total)
        </h3>
        <p style={{ margin: '0 0 14px', fontSize: 13, color: 'var(--text-subtle)' }}>
          Showing the 12 most recent polls with posterior house-effect bias removed.
        </p>
        <div style={{ overflowX: 'auto' }}>
          <table>
            <thead>
              <tr>
                <th>Date</th>
                <th>Pollster</th>
                <th>N</th>
                <th>RN (Raw → Adj)</th>
                <th>Centre (Raw → Adj)</th>
                <th>PS-Éco (Raw → Adj)</th>
                <th>LFI (Raw → Adj)</th>
              </tr>
            </thead>
            <tbody>
              {[...activePolls]
                .reverse()
                .slice(0, 12)
                .map((p) => (
                  <tr key={p.poll_id}>
                    <td className="mono">{p.fieldwork_end}</td>
                    <td style={{ fontWeight: 600 }}>{p.pollster}</td>
                    <td className="mono">{p.sample_size}</td>
                    <td className="mono">
                      {(p.raw.RN * 100).toFixed(1)}% → <strong>{(p.adjusted.RN * 100).toFixed(1)}%</strong>
                    </td>
                    <td className="mono">
                      {(p.raw.CEN * 100).toFixed(1)}% → <strong>{(p.adjusted.CEN * 100).toFixed(1)}%</strong>
                    </td>
                    <td className="mono">
                      {(p.raw.SOC_ECO * 100).toFixed(1)}% → <strong>{(p.adjusted.SOC_ECO * 100).toFixed(1)}%</strong>
                    </td>
                    <td className="mono">
                      {(p.raw.LFI * 100).toFixed(1)}% → <strong>{(p.adjusted.LFI * 100).toFixed(1)}%</strong>
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
