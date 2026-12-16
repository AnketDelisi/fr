import React, { useMemo, useState } from 'react';
import { SeatSummary } from '../types';

interface HemicycleProps {
  seats: SeatSummary[];
  totalSeats?: number;
}

interface SeatDot {
  x: number;
  y: number;
  bloc: SeatSummary;
  seatNumber: number;
}

// Spectrum order left-to-right for the Assemblée Nationale hemicycle
const SPECTRUM_ORDER = ['EXG', 'LFI', 'SOC_ECO', 'CEN', 'DIV', 'LR', 'RN', 'REC'];

export const Hemicycle: React.FC<HemicycleProps> = ({ seats, totalSeats = 577 }) => {
  const [hoveredBloc, setHoveredBloc] = useState<SeatSummary | null>(null);

  const dots = useMemo(() => {
    // Allocate exactly totalSeats dots proportional to median (adjusted to hit 577 cleanly)
    const ordered = [...seats].sort(
      (a, b) => SPECTRUM_ORDER.indexOf(a.bloc) - SPECTRUM_ORDER.indexOf(b.bloc)
    );
    const counts = ordered.map((s) => s.median);
    let diff = totalSeats - counts.reduce((acc, v) => acc + v, 0);
    if (diff !== 0) {
      const largestIdx = ordered.reduce(
        (best, cur, idx) => (cur.median > ordered[best].median ? idx : best),
        0
      );
      counts[largestIdx] = Math.max(0, counts[largestIdx] + diff);
    }

    const blocPool: SeatSummary[] = [];
    ordered.forEach((s, idx) => {
      for (let i = 0; i < counts[idx]; i++) {
        blocPool.push(s);
      }
    });

    // Generate 12 concentric semicircular rows summing to 577 seats
    const nRows = 12;
    const innerR = 95;
    const rowGap = 15.5;
    const radii = Array.from({ length: nRows }, (_, r) => innerR + r * rowGap);
    const rawPerRow = radii.map((r) => Math.round((r / radii.reduce((a, b) => a + b, 0)) * totalSeats));
    const rowDiff = totalSeats - rawPerRow.reduce((a, b) => a + b, 0);
    rawPerRow[nRows - 1] += rowDiff;

    const coords: { x: number; y: number; angle: number }[] = [];
    const cx = 310;
    const cy = 285;

    rawPerRow.forEach((count, rIdx) => {
      const r = radii[rIdx];
      for (let i = 0; i < count; i++) {
        // Angle from pi (left) to 0 (right)
        const frac = count === 1 ? 0.5 : i / (count - 1);
        const angle = Math.PI * (1 - frac);
        coords.push({
          x: cx + r * Math.cos(angle),
          y: cy - r * Math.sin(angle),
          angle,
        });
      }
    });

    // Sort all seats by angle descending (left -> right) so blocs fill as contiguous wedges
    coords.sort((a, b) => b.angle - a.angle);

    return coords.map((pt, i): SeatDot => ({
      x: pt.x,
      y: pt.y,
      bloc: blocPool[i] ?? ordered[0],
      seatNumber: i + 1,
    }));
  }, [seats, totalSeats]);

  return (
    <div style={{ position: 'relative' }}>
      <svg
        viewBox="0 0 620 315"
        style={{ width: '100%', maxHeight: 330, display: 'block' }}
        role="img"
        aria-label="Assemblée Nationale 577-seat hemicycle projection"
      >
        {/* Majority 289 dashed center line */}
        <line
          x1={310}
          y1={12}
          x2={310}
          y2={200}
          stroke="#94a3b8"
          strokeWidth={1.5}
          strokeDasharray="4 4"
        />
        <text
          x={310}
          y={10}
          textAnchor="middle"
          fontSize={10}
          fontWeight={600}
          fill="#64748b"
        >
          289 Majority
        </text>

        {dots.map((d) => {
          const isDimmed = hoveredBloc && hoveredBloc.bloc !== d.bloc.bloc;
          return (
            <circle
              key={d.seatNumber}
              cx={d.x}
              cy={d.y}
              r={4.2}
              fill={d.bloc.color}
              opacity={isDimmed ? 0.22 : 0.94}
              style={{ cursor: 'pointer', transition: 'opacity 0.12s ease' }}
              onMouseEnter={() => setHoveredBloc(d.bloc)}
              onMouseLeave={() => setHoveredBloc(null)}
            />
          );
        })}

        {/* Center label */}
        <text x={310} y={248} textAnchor="middle" fontSize={26} fontWeight={700} fill="#0f172a">
          {hoveredBloc ? hoveredBloc.median : totalSeats}
        </text>
        <text x={310} y={268} textAnchor="middle" fontSize={12} fontWeight={600} fill="#475569">
          {hoveredBloc
            ? `${hoveredBloc.name} (${hoveredBloc.q05}–${hoveredBloc.q95} seats)`
            : 'Projected Assemblée Nationale'}
        </text>
      </svg>

      {/* Compact legend */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'center',
          gap: '8px 14px',
          marginTop: 8,
        }}
      >
        {seats
          .filter((s) => s.median > 0 || s.q95 > 0)
          .map((s) => (
            <button
              key={s.bloc}
              type="button"
              onMouseEnter={() => setHoveredBloc(s)}
              onMouseLeave={() => setHoveredBloc(null)}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                background: hoveredBloc?.bloc === s.bloc ? '#f1f5f9' : 'transparent',
                border: 'none',
                borderRadius: 6,
                padding: '3px 7px',
                cursor: 'pointer',
                fontSize: 12.5,
                color: '#334155',
              }}
            >
              <span className="dot" style={{ background: s.color }} />
              <span style={{ fontWeight: 600 }}>{s.short_name}</span>
              <span className="mono" style={{ color: '#64748b' }}>
                {s.median}
              </span>
            </button>
          ))}
      </div>
    </div>
  );
};
