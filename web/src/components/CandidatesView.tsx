import React, { useMemo, useState } from 'react';
import { BlocMeta, CandidatesData, SimulatorData } from '../types';
import { WhatIfSimulator } from './WhatIfSimulator';

interface CandidatesViewProps {
  data: CandidatesData;
  blocs: BlocMeta[];
  simulator?: SimulatorData | null;
}

export const CandidatesView: React.FC<CandidatesViewProps> = ({ data, blocs, simulator }) => {
  const [selectedBloc, setSelectedBloc] = useState<string>('ALL');
  const [search, setSearch] = useState<string>('');

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return data.candidates.filter((c) => {
      if (selectedBloc !== 'ALL' && c.bloc !== selectedBloc) return false;
      if (!q) return true;
      return (
        c.name.toLowerCase().includes(q) ||
        c.party.toLowerCase().includes(q) ||
        c.bloc.toLowerCase().includes(q)
      );
    });
  }, [data.candidates, selectedBloc, search]);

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
            marginBottom: 14,
          }}
        >
          <div>
            <h3 style={{ margin: 0, fontSize: 19 }}>
              2027 Presidential Field — Hierarchical Candidate Simulation ({data.n_candidates} candidates)
            </h3>
            <p style={{ margin: '2px 0 0', fontSize: 13, color: 'var(--text-subtle)' }}>
              Couples bloc-level Election Day posterior draws with nomination/entry probabilities, within-bloc vote-splitting, and candidate-specific Round 2 transfers.
            </p>
          </div>
          <input
            type="search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search candidate (e.g. Lisnard, Philippe)..."
            style={{
              padding: '8px 12px',
              borderRadius: 8,
              border: '1px solid var(--border)',
              fontSize: 13.5,
              minWidth: 260,
            }}
          />
        </div>

        {/* Bloc filter pills */}
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 16 }}>
          <button
            type="button"
            className={`pill-toggle ${selectedBloc === 'ALL' ? '' : 'off'}`}
            onClick={() => setSelectedBloc('ALL')}
          >
            All Blocs ({data.candidates.length})
          </button>
          {blocs.map((b) => (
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

        <div style={{ overflowX: 'auto' }}>
          <table>
            <thead>
              <tr>
                <th>Candidate</th>
                <th>Bloc</th>
                <th>Entry Prob</th>
                <th>Live Polls</th>
                <th>Polled Avg</th>
                <th>If Running (90% CrI)</th>
                <th>Top 2 (R2)</th>
                <th>Win Élysée</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((c) => (
                <tr key={c.id}>
                  <td>
                    <div style={{ fontWeight: 600 }}>{c.name}</div>
                    <div style={{ fontSize: 11.5, color: 'var(--text-subtle)' }}>{c.party}</div>
                  </td>
                  <td>
                    <span className="badge" style={{ background: c.color, color: '#fff' }}>
                      {c.bloc}
                    </span>
                  </td>
                  <td className="mono">{(c.entry_prob * 100).toFixed(0)}%</td>
                  <td className="mono" style={{ color: 'var(--text-muted)' }}>
                    {c.n_polls_observed > 0 ? `${c.n_polls_observed} polls` : 'Prior only'}
                  </td>
                  <td className="mono">
                    {c.polled_mean !== null ? `${(c.polled_mean * 100).toFixed(1)}%` : '—'}
                  </td>
                  <td className="mono">
                    <strong>{(c.cond_r1_median * 100).toFixed(1)}%</strong>{' '}
                    <span style={{ color: 'var(--text-subtle)', fontSize: 12 }}>
                      ({(c.cond_r1_q05 * 100).toFixed(1)}–{(c.cond_r1_q95 * 100).toFixed(1)}%)
                    </span>
                  </td>
                  <td className="mono">{(c.prob_r2 * 100).toFixed(1)}%</td>
                  <td className="mono" style={{ fontWeight: 700 }}>
                    {(c.prob_win * 100).toFixed(1)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {simulator && <WhatIfSimulator simData={simulator} />}
    </div>
  );
};
