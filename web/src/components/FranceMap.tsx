import React, { useState } from 'react';
import { BlocMeta, DepartementForecast } from '../types';

interface FranceMapProps {
  departements: DepartementForecast[];
  blocs: BlocMeta[];
  onSelectDept?: (deptCode: string) => void;
}

// Metropolitan French départements positioned on a geographic grid (col 0..14, row 0..13)
// preserving real North-South & West-East spatial topology without distortion
const DEPT_GRID: Record<string, [number, number]> = {
  '59': [8, 0], '62': [7, 0],
  '80': [7, 1], '02': [8, 1], '08': [9, 1],
  '76': [5, 2], '60': [7, 2], '51': [9, 2], '55': [10, 2], '57': [11, 2], '67': [12, 2],
  '50': [3, 2], '14': [4, 2], '27': [5, 3], '95': [7, 3], '77': [8, 3], '10': [9, 3], '54': [11, 3], '68': [12, 3],
  '29': [0, 3], '22': [1, 3], '35': [2, 3], '61': [4, 3], '78': [6, 3], '75': [7, 3.6], '92': [6.6, 3.9], '93': [7.4, 3.6], '94': [7.4, 4.1], '91': [7, 4.5], '52': [10, 3], '88': [11, 4],
  '56': [1, 4], '44': [2, 4], '53': [3, 4], '72': [4, 4], '28': [5, 4], '45': [6, 4], '89': [8, 4], '21': [9, 4], '70': [11, 5], '90': [12, 4],
  '85': [2, 5], '49': [3, 5], '37': [4, 5], '41': [5, 5], '18': [6, 5], '58': [7, 5], '71': [9, 5], '25': [11, 6], '39': [10, 6],
  '79': [3, 6], '86': [4, 6], '36': [5, 6], '03': [7, 6], '69': [9, 6], '01': [10, 7], '74': [12, 6],
  '17': [2, 7], '16': [3, 7], '87': [4, 7], '23': [5, 7], '63': [7, 7], '42': [8, 7], '38': [10, 8], '73': [11, 7],
  '33': [2, 8], '24': [4, 8], '19': [5, 8], '15': [6, 8], '43': [7, 8], '07': [8, 8], '26': [9, 8], '05': [11, 8],
  '40': [2, 9], '47': [3, 9], '46': [5, 9], '12': [6, 9], '48': [7, 9], '30': [8, 9], '84': [9, 9], '04': [11, 9], '06': [12, 9],
  '64': [2, 10], '32': [3, 10], '82': [4, 10], '81': [5, 10], '34': [7, 10], '13': [9, 10], '83': [11, 10],
  '65': [3, 11], '31': [4, 11], '09': [5, 11], '11': [6, 11], '66': [6, 12],
  // Corse
  '2B': [13, 11], '2A': [13, 12],
};

const OVERSEAS_TILES: { code: string; label: string }[] = [
  { code: '971', label: '971 Guad.' },
  { code: '972', label: '972 Mart.' },
  { code: '973', label: '973 Guy.' },
  { code: '974', label: '974 Réun.' },
  { code: '975', label: '975 SPM' },
  { code: '976', label: '976 May.' },
  { code: '977', label: '977 SB/SM' },
  { code: '986', label: '986 W&F' },
  { code: '987', label: '987 Poly.' },
  { code: '988', label: '988 NC' },
  { code: '99', label: '99 Étranger' },
];

export const FranceMap: React.FC<FranceMapProps> = ({
  departements,
  blocs,
  onSelectDept,
}) => {
  const [hovered, setHovered] = useState<DepartementForecast | null>(null);
  const deptMap = Object.fromEntries(departements.map((d) => [d.dept_code, d]));
  const blocMap = Object.fromEntries(blocs.map((b) => [b.id, b]));

  const tileW = 36;
  const tileH = 31;
  const padX = 18;
  const padY = 16;

  return (
    <div className="card">
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'flex-start',
          flexWrap: 'wrap',
          gap: 12,
          marginBottom: 10,
        }}
      >
        <div>
          <h3 style={{ margin: 0, fontSize: 19 }}>
            France Legislative Map — 107 Electoral Territories
          </h3>
          <p style={{ margin: '2px 0 0', fontSize: 13, color: 'var(--text-subtle)' }}>
            Colored by projected leading bloc per département (hover for seat breakdown, click to filter table)
          </p>
        </div>

        {hovered && (
          <div
            style={{
              background: 'var(--surface-muted)',
              border: '1px solid var(--border)',
              borderRadius: 8,
              padding: '6px 12px',
              fontSize: 12.5,
            }}
          >
            <strong>
              {hovered.dept_code} — {hovered.dept_name}
            </strong>{' '}
            ({hovered.total_seats} seats):{' '}
            {Object.entries(hovered.expected_seats)
              .filter(([, v]) => v >= 0.2)
              .sort((a, b) => b[1] - a[1])
              .map(([b, v]) => `${blocMap[b]?.short_name ?? b} ${v.toFixed(1)}`)
              .join(' · ')}
          </div>
        )}
      </div>

      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 18, alignItems: 'flex-start' }}>
        <svg
          viewBox="0 0 545 430"
          style={{ width: '100%', maxWidth: 560, height: 'auto', display: 'block' }}
          role="img"
          aria-label="Map of French départements colored by projected legislative leader"
        >
          {Object.entries(DEPT_GRID).map(([code, [col, row]]) => {
            const d = deptMap[code];
            if (!d) return null;
            const leadColor = blocMap[d.leading_bloc]?.color ?? '#64748b';
            const leadSeats = d.expected_seats[d.leading_bloc] ?? 0;
            const dominance = Math.min(1, 0.55 + 0.45 * (leadSeats / Math.max(1, d.total_seats)));
            const x = padX + col * tileW;
            const y = padY + row * tileH;
            const isSel = hovered?.dept_code === code;
            return (
              <g
                key={code}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHovered(d)}
                onMouseLeave={() => setHovered(null)}
                onClick={() => onSelectDept?.(d.dept_name)}
              >
                <rect
                  x={x}
                  y={y}
                  width={tileW - 4}
                  height={tileH - 4}
                  rx={5}
                  fill={leadColor}
                  fillOpacity={dominance}
                  stroke={isSel ? '#111827' : '#ffffff'}
                  strokeWidth={isSel ? 2 : 1}
                />
                <text
                  x={x + (tileW - 4) / 2}
                  y={y + (tileH - 4) / 2 + 4}
                  textAnchor="middle"
                  fontSize={10.5}
                  fontWeight={700}
                  fill="#ffffff"
                >
                  {code}
                </text>
              </g>
            );
          })}
        </svg>

        {/* Outre-mer & Français de l'étranger inset */}
        <div style={{ flex: '1 1 200px', minWidth: 200 }}>
          <div style={{ fontSize: 12, fontWeight: 700, textTransform: 'uppercase', color: 'var(--text-subtle)', marginBottom: 8 }}>
            Outre-mer &amp; Étranger
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(96px, 1fr))', gap: 6 }}>
            {OVERSEAS_TILES.map((t) => {
              const d = deptMap[t.code];
              if (!d) return null;
              const c = blocMap[d.leading_bloc]?.color ?? '#64748b';
              return (
                <button
                  key={t.code}
                  type="button"
                  onMouseEnter={() => setHovered(d)}
                  onMouseLeave={() => setHovered(null)}
                  onClick={() => onSelectDept?.(d.dept_name)}
                  style={{
                    background: c,
                    color: '#fff',
                    border: 'none',
                    borderRadius: 6,
                    padding: '6px 8px',
                    fontSize: 11.5,
                    fontWeight: 600,
                    cursor: 'pointer',
                    textAlign: 'left',
                  }}
                >
                  {t.label} ({d.total_seats})
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
