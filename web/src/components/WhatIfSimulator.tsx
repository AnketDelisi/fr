import React, { useMemo, useState } from 'react';
import { SimulatorData } from '../types';

interface WhatIfSimulatorProps {
  simData: SimulatorData;
}

const PRESETS: { label: string; ids: string[] }[] = [
  {
    label: 'Consensus Lineup (Le Pen + Lisnard + Philippe)',
    ids: ['le_pen', 'melenchon', 'glucksmann', 'tondelier', 'roussel', 'philippe', 'lisnard', 'zemmour', 'villepin', 'arthaud'],
  },
  {
    label: 'Bardella + Lisnard Sole Right-Centre',
    ids: ['bardella', 'melenchon', 'glucksmann', 'tondelier', 'roussel', 'lisnard', 'zemmour', 'villepin', 'arthaud'],
  },
  {
    label: 'United Left (Glucksmann) vs Le Pen',
    ids: ['le_pen', 'glucksmann', 'philippe', 'lisnard', 'retailleau', 'zemmour', 'arthaud'],
  },
  {
    label: 'Full Split Field',
    ids: ['le_pen', 'melenchon', 'glucksmann', 'tondelier', 'roussel', 'philippe', 'attal', 'lisnard', 'retailleau', 'zemmour', 'villepin', 'arthaud'],
  },
];

// Deterministic Box-Muller Normal generator for crisp, jitter-free live browser simulation
function createRng(seed: number) {
  let s = seed >>> 0;
  const rand = () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const randn = () => {
    const u1 = Math.max(1e-8, rand());
    const u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
  return { randn };
}

export const WhatIfSimulator: React.FC<WhatIfSimulatorProps> = ({ simData }) => {
  const [activeIds, setActiveIds] = useState<Set<string>>(() => {
    const s = new Set<string>();
    simData.candidates.forEach((c) => {
      if (c.default_active) s.add(c.id);
    });
    return s;
  });

  const toggleCandidate = (id: string) => {
    setActiveIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) {
        if (next.size <= 2) return prev;
        next.delete(id);
      } else {
        next.add(id);
      }
      return next;
    });
  };

  const simResult = useMemo(() => {
    const active = simData.candidates.filter((c) => activeIds.has(c.id));
    if (active.length < 2) return [];

    const nDraws = 1500;
    const nCands = active.length;
    const rng = createRng(2027);

    const shareSums = new Float64Array(nCands);
    const sharesAll: number[][] = Array.from({ length: nCands }, () => []);
    const r2Counts = new Int32Array(nCands);
    const winCounts = new Int32Array(nCands);

    for (let d = 0; d < nDraws; d++) {
      const utils = new Float64Array(nCands + 1); // +1 for 'other' = 0
      let maxU = 0;
      for (let i = 0; i < nCands; i++) {
        const u = active[i].u_mean + active[i].u_sd * rng.randn();
        utils[i] = u;
        if (u > maxU) maxU = u;
      }
      utils[nCands] = 0;

      let expSum = 0;
      const exps = new Float64Array(nCands + 1);
      for (let i = 0; i <= nCands; i++) {
        const e = Math.exp(utils[i] - maxU);
        exps[i] = e;
        expSum += e;
      }

      let best1 = 0;
      let best2 = 1;
      if (exps[1] > exps[0]) {
        best1 = 1;
        best2 = 0;
      }

      for (let i = 0; i < nCands; i++) {
        const sh = exps[i] / expSum;
        shareSums[i] += sh;
        sharesAll[i].push(sh);
        if (i >= 2) {
          if (sh > exps[best1] / expSum) {
            best2 = best1;
            best1 = i;
          } else if (sh > exps[best2] / expSum) {
            best2 = i;
          }
        }
      }

      r2Counts[best1]++;
      r2Counts[best2]++;

      const idA = active[best1].id;
      const idB = active[best2].id;
      const [c1, c2] = idA < idB ? [idA, idB] : [idB, idA];
      const pairInfo = simData.r2_pairs[`${c1}__${c2}`];
      const shC1 = pairInfo
        ? pairInfo.mean_share_c1 + pairInfo.sd_share_c1 * rng.randn()
        : 0.5 + 0.05 * rng.randn();
      const winnerId = shC1 >= 0.5 ? c1 : c2;
      const wIdx = winnerId === idA ? best1 : best2;
      winCounts[wIdx]++;
    }

    return active
      .map((c, i) => {
        const sorted = [...sharesAll[i]].sort((a, b) => a - b);
        return {
          ...c,
          r1Median: sorted[Math.floor(nDraws * 0.5)],
          r1Q05: sorted[Math.floor(nDraws * 0.05)],
          r1Q95: sorted[Math.floor(nDraws * 0.95)],
          probR2: r2Counts[i] / nDraws,
          probWin: winCounts[i] / nDraws,
        };
      })
      .sort((a, b) => b.probWin - a.probWin || b.r1Median - a.r1Median);
  }, [simData, activeIds]);

  return (
    <div className="card">
      <div style={{ marginBottom: 14 }}>
        <h3 style={{ margin: 0, fontSize: 20 }}>Interactive &ldquo;What-If&rdquo; 2027 Ballot Simulator</h3>
        <p style={{ margin: '2px 0 0', fontSize: 13, color: 'var(--text-subtle)' }}>
          Toggle candidates in or out of Round 1 to run a live 1,500-draw Luce softmax + hierarchical Round 2 Monte Carlo simulation directly in your browser.
        </p>
      </div>

      {/* Presets */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 12 }}>
        {PRESETS.map((p) => (
          <button
            key={p.label}
            type="button"
            className="pill-toggle"
            style={{ background: 'var(--surface-muted)' }}
            onClick={() => setActiveIds(new Set(p.ids))}
          >
            {p.label}
          </button>
        ))}
      </div>

      {/* Candidate toggles */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 16 }}>
        {simData.candidates.map((c) => {
          const on = activeIds.has(c.id);
          return (
            <button
              key={c.id}
              type="button"
              className={`pill-toggle ${on ? '' : 'off'}`}
              onClick={() => toggleCandidate(c.id)}
            >
              <span className="dot" style={{ background: c.color }} />
              {c.name} ({c.bloc})
            </button>
          );
        })}
      </div>

      {/* Live simulation results */}
      <div style={{ overflowX: 'auto' }}>
        <table>
          <thead>
            <tr>
              <th>Candidate</th>
              <th>Bloc</th>
              <th>Simulated R1</th>
              <th>90% CrI</th>
              <th>Reach R2</th>
              <th style={{ minWidth: 160 }}>Win Élysée</th>
            </tr>
          </thead>
          <tbody>
            {simResult.map((r) => (
              <tr key={r.id}>
                <td style={{ fontWeight: 600 }}>{r.name}</td>
                <td>
                  <span className="badge" style={{ background: r.color, color: '#fff', borderColor: r.color }}>
                    {r.bloc}
                  </span>
                </td>
                <td className="mono" style={{ fontWeight: 700 }}>{(r.r1Median * 100).toFixed(1)}%</td>
                <td className="mono" style={{ color: 'var(--text-muted)' }}>
                  {(r.r1Q05 * 100).toFixed(1)}–{(r.r1Q95 * 100).toFixed(1)}%
                </td>
                <td className="mono">{(r.probR2 * 100).toFixed(1)}%</td>
                <td>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <div className="prob-bar-bg">
                      <div
                        style={{
                          width: `${Math.min(100, r.probWin * 100)}%`,
                          height: '100%',
                          background: r.color,
                        }}
                      />
                    </div>
                    <span className="mono" style={{ fontWeight: 700, minWidth: 44, textAlign: 'right' }}>
                      {(r.probWin * 100).toFixed(1)}%
                    </span>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
