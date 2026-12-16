import React, { useMemo, useState } from 'react';
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  CandidateMetaItem,
  CandidatePollDot,
  CandidateTrajectoryPoint,
} from '../types';

interface CandidatePollingChartProps {
  title: string;
  candidates: CandidateMetaItem[];
  trajectory: CandidateTrajectoryPoint[];
  polls: CandidatePollDot[];
}

const CANDIDATE_STYLE: Record<string, { color: string; dashed?: boolean }> = {
  le_pen: { color: '#0d378a' },
  bardella: { color: '#2563eb', dashed: true },
  melenchon: { color: '#cc2443' },
  glucksmann: { color: '#e11d74' },
  tondelier: { color: '#16a34a' },
  roussel: { color: '#dc2626', dashed: true },
  philippe: { color: '#d97706' },
  attal: { color: '#f59e0b', dashed: true },
  lisnard: { color: '#0284c7' },
  retailleau: { color: '#1e3a8a', dashed: true },
  wauquiez: { color: '#3b82f6', dashed: true },
  zemmour: { color: '#312e81' },
  knafo: { color: '#4c1d95', dashed: true },
  villepin: { color: '#64748b' },
};

const DEFAULT_VISIBLE = new Set([
  'le_pen',
  'bardella',
  'lisnard',
  'philippe',
  'melenchon',
  'glucksmann',
]);

export const CandidatePollingChart: React.FC<CandidatePollingChartProps> = ({
  title,
  candidates,
  trajectory,
  polls,
}) => {
  const [visible, setVisible] = useState<Record<string, boolean>>(() => {
    const init: Record<string, boolean> = {};
    candidates.forEach((c) => {
      init[c.id] = DEFAULT_VISIBLE.has(c.id);
    });
    return init;
  });

  const toggle = (id: string) => {
    setVisible((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const combinedData = useMemo(() => {
    const trajRows = trajectory.map((pt) => {
      const row: Record<string, number | string> = {
        ts: new Date(pt.date).getTime(),
        date: pt.date,
      };
      candidates.forEach((c) => {
        const q = pt.candidates[c.id];
        if (q) {
          row[`${c.id}_med`] = Number((q.median * 100).toFixed(2));
          row[`${c.id}_band`] = [
            Number((q.q05 * 100).toFixed(2)),
            Number((q.q95 * 100).toFixed(2)),
          ] as unknown as number;
        }
      });
      return row;
    });

    const pollRows = polls.map((p) => {
      const row: Record<string, number | string> = {
        ts: new Date(p.mid_date).getTime(),
        date: p.mid_date,
        pollster: p.pollster,
      };
      candidates.forEach((c) => {
        if (p.shares[c.id] !== undefined) {
          row[`${c.id}_dot`] = Number((p.shares[c.id] * 100).toFixed(2));
        }
      });
      return row;
    });

    return [...trajRows, ...pollRows].sort((a, b) => Number(a.ts) - Number(b.ts));
  }, [trajectory, polls, candidates]);

  const formatTick = (ts: number) =>
    new Date(ts).toLocaleDateString('en-US', { month: 'short', year: '2-digit' });

  return (
    <div className="card">
      <div style={{ marginBottom: 12 }}>
        <h3 style={{ margin: 0, fontSize: 20 }}>{title}</h3>
        <p style={{ margin: '2px 0 0', fontSize: 13, color: 'var(--text-subtle)' }}>
          Luce Masked-Softmax posterior median (90% credible band) &amp; live FR+EN Wikipedia polls — conditional on candidate running
        </p>
      </div>

      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 14 }}>
        {candidates.map((c) => {
          const st = CANDIDATE_STYLE[c.id] ?? { color: c.color };
          const on = visible[c.id];
          return (
            <button
              key={c.id}
              type="button"
              className={`pill-toggle ${on ? '' : 'off'}`}
              onClick={() => toggle(c.id)}
            >
              <span className="dot" style={{ background: st.color }} />
              {c.name.split(' ').slice(-1)[0]}
            </button>
          );
        })}
      </div>

      <div style={{ width: '100%', height: 370 }}>
        <ResponsiveContainer>
          <ComposedChart data={combinedData} margin={{ top: 10, right: 16, left: -10, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e0d5" />
            <XAxis
              dataKey="ts"
              type="number"
              domain={['dataMin', 'dataMax']}
              tickFormatter={formatTick}
              tick={{ fontSize: 12, fill: '#6b7280' }}
            />
            <YAxis domain={[0, 42]} unit="%" tick={{ fontSize: 12, fill: '#6b7280' }} />
            <Tooltip
              labelFormatter={(val) =>
                new Date(Number(val)).toLocaleDateString('en-US', {
                  month: 'short',
                  day: 'numeric',
                  year: 'numeric',
                })
              }
              formatter={(value: unknown, name: string) => {
                if (Array.isArray(value)) {
                  return [`${value[0]}% – ${value[1]}%`, name];
                }
                return [`${Number(value).toFixed(1)}%`, name];
              }}
            />

            {candidates.map((c) => {
              if (!visible[c.id]) return null;
              const st = CANDIDATE_STYLE[c.id] ?? { color: c.color };
              return (
                <React.Fragment key={c.id}>
                  <Area
                    type="monotone"
                    dataKey={`${c.id}_band`}
                    name={`${c.name} 90% CrI`}
                    stroke="none"
                    fill={st.color}
                    fillOpacity={0.11}
                    connectNulls
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey={`${c.id}_med`}
                    name={c.name}
                    stroke={st.color}
                    strokeWidth={2.5}
                    strokeDasharray={st.dashed ? '6 4' : undefined}
                    dot={false}
                    connectNulls
                    isAnimationActive={false}
                  />
                  <Scatter
                    dataKey={`${c.id}_dot`}
                    name={`${c.name} poll`}
                    fill={st.color}
                    fillOpacity={0.38}
                    isAnimationActive={false}
                  />
                </React.Fragment>
              );
            })}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};
