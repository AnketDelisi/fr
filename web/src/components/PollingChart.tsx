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
import { BlocMeta, PollRecord, TrajectoryPoint } from '../types';

interface PollingChartProps {
  title: string;
  trajectory: TrajectoryPoint[];
  polls: PollRecord[];
  blocs: BlocMeta[];
}

export const PollingChart: React.FC<PollingChartProps> = ({
  title,
  trajectory,
  polls,
  blocs,
}) => {
  const [visibleBlocs, setVisibleBlocs] = useState<Record<string, boolean>>(() => {
    const init: Record<string, boolean> = {};
    blocs.forEach((b) => {
      init[b.id] = !['EXG', 'DIV'].includes(b.id);
    });
    return init;
  });
  const [showAdjustedDots, setShowAdjustedDots] = useState(false);

  const toggleBloc = (id: string) => {
    setVisibleBlocs((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const chartData = useMemo(() => {
    const trajPoints = trajectory.map((pt) => {
      const row: Record<string, number | string> = {
        ts: new Date(pt.date).getTime(),
        date: pt.date,
        kind: 'latent',
      };
      blocs.forEach((b) => {
        const q = pt.blocs[b.id];
        if (q) {
          row[`${b.id}_med`] = Number((q.median * 100).toFixed(2));
          row[`${b.id}_band`] = [
            Number((q.q05 * 100).toFixed(2)),
            Number((q.q95 * 100).toFixed(2)),
          ] as unknown as number;
        }
      });
      return row;
    });

    const pollPoints = polls.map((p) => {
      const src = showAdjustedDots ? p.adjusted : p.raw;
      const row: Record<string, number | string> = {
        ts: new Date(p.mid_date).getTime(),
        date: p.mid_date,
        pollster: p.pollster,
        sample_size: p.sample_size,
        kind: 'poll',
      };
      blocs.forEach((b) => {
        row[`${b.id}_dot`] = Number(((src[b.id] ?? 0) * 100).toFixed(2));
      });
      return row;
    });

    return { trajPoints, pollPoints, combined: [...trajPoints, ...pollPoints].sort((a, b) => Number(a.ts) - Number(b.ts)) };
  }, [trajectory, polls, blocs, showAdjustedDots]);

  const formatTick = (ts: number) => {
    const d = new Date(ts);
    return d.toLocaleDateString('en-US', { month: 'short', year: '2-digit' });
  };

  return (
    <div className="card">
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: 12,
          marginBottom: 14,
        }}
      >
        <div>
          <h3 style={{ margin: 0, fontSize: 19 }}>{title}</h3>
          <p style={{ margin: '2px 0 0', fontSize: 13, color: 'var(--text-subtle)' }}>
            Posterior median trajectory with 90% credible bands &amp; {showAdjustedDots ? 'bias-adjusted' : 'raw'} polls
          </p>
        </div>

        <button
          type="button"
          className="pill-toggle"
          onClick={() => setShowAdjustedDots((v) => !v)}
          style={{ background: showAdjustedDots ? '#eff6ff' : '#fff', borderColor: showAdjustedDots ? '#93c5fd' : 'var(--border)' }}
        >
          Dots: {showAdjustedDots ? 'Bias-Adjusted' : 'Raw Polls'}
        </button>
      </div>

      {/* Bloc toggles */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 14 }}>
        {blocs.map((b) => {
          const on = visibleBlocs[b.id];
          return (
            <button
              key={b.id}
              type="button"
              className={`pill-toggle ${on ? '' : 'off'}`}
              onClick={() => toggleBloc(b.id)}
            >
              <span className="dot" style={{ background: b.color }} />
              {b.short_name}
            </button>
          );
        })}
      </div>

      <div style={{ width: '100%', height: 350 }}>
        <ResponsiveContainer>
          <ComposedChart data={chartData.combined} margin={{ top: 10, right: 16, left: -10, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis
              dataKey="ts"
              type="number"
              domain={['dataMin', 'dataMax']}
              tickFormatter={formatTick}
              tick={{ fontSize: 12, fill: '#64748b' }}
            />
            <YAxis
              domain={[0, 42]}
              unit="%"
              tick={{ fontSize: 12, fill: '#64748b' }}
            />
            <Tooltip
              labelFormatter={(val) => {
                const d = new Date(Number(val));
                return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
              }}
              formatter={(value: unknown, name: string) => {
                if (Array.isArray(value)) {
                  return [`${value[0]}% – ${value[1]}%`, name];
                }
                return [`${Number(value).toFixed(1)}%`, name];
              }}
            />

            {blocs.map((b) =>
              visibleBlocs[b.id] ? (
                <React.Fragment key={b.id}>
                  <Area
                    type="monotone"
                    dataKey={`${b.id}_band`}
                    name={`${b.short_name} 90% CrI`}
                    stroke="none"
                    fill={b.color}
                    fillOpacity={0.12}
                    connectNulls
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey={`${b.id}_med`}
                    name={b.short_name}
                    stroke={b.color}
                    strokeWidth={2.5}
                    dot={false}
                    connectNulls
                    isAnimationActive={false}
                  />
                  <Scatter
                    dataKey={`${b.id}_dot`}
                    name={`${b.short_name} poll`}
                    fill={b.color}
                    fillOpacity={0.45}
                    isAnimationActive={false}
                  />
                </React.Fragment>
              ) : null
            )}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};
