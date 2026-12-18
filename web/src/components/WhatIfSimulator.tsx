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

// Deterministic RNG for jitter-free live browser simulation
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
  return { rand, randn };
}

type SimMode = 'toggles' | 'sliders';

export const WhatIfSimulator: React.FC<WhatIfSimulatorProps> = ({ simData }) => {
  const [simMode, setSimMode] = useState<SimMode>('toggles');
  const [activeIds, setActiveIds] = useState<Set<string>>(() => {
    const s = new Set<string>();
    simData.candidates.forEach((c) => {
      if (c.default_active) s.add(c.id);
    });
    return s;
  });

  const [entryProbs, setEntryProbs] = useState<Record<string, number>>(() => {
    const out: Record<string, number> = {};
    simData.candidates.forEach((c) => {
      out[c.id] = simData.entry_probs?.[c.id] ?? c.entry_prob ?? (c.default_active ? 1.0 : 0.25);
    });
    return out;
  });

  const hasExactDraws = Array.isArray(simData.u_draws) && simData.u_draws.length >= 100;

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

  const resetSliders = () => {
    const out: Record<string, number> = {};
    simData.candidates.forEach((c) => {
      out[c.id] = simData.entry_probs?.[c.id] ?? c.entry_prob ?? (c.default_active ? 1.0 : 0.25);
    });
    setEntryProbs(out);
  };

  const simResult = useMemo(() => {
    const cands = simData.candidates;
    const nAll = cands.length;
    if (nAll < 2) return [];

    const idToIdx = new Map<string, number>();
    cands.forEach((c, idx) => idToIdx.set(c.id, idx));

    const nDraws = hasExactDraws ? simData.u_draws!.length : 1000;
    const rng = createRng(202704);

    const exclGroups = simData.exclusive_groups ?? {};
    const exclMembers = new Set<string>();
    Object.values(exclGroups).forEach((grp) => grp.forEach((m) => exclMembers.add(m)));

    const sharesWhenActive: number[][] = Array.from({ length: nAll }, () => []);
    const activeCounts = new Int32Array(nAll);
    const r2Counts = new Int32Array(nAll);
    const winCounts = new Int32Array(nAll);

    for (let d = 0; d < nDraws; d++) {
      const act = new Uint8Array(nAll);

      if (simMode === 'toggles') {
        for (let i = 0; i < nAll; i++) {
          if (activeIds.has(cands[i].id)) act[i] = 1;
        }
      } else {
        // Respect exclusive nomination groups first
        Object.values(exclGroups).forEach((grp) => {
          const valid = grp.filter((m) => idToIdx.has(m));
          if (!valid.length) return;
          const weights = valid.map((m) => Math.max(0, entryProbs[m] ?? 0));
          const wSum = weights.reduce((a, b) => a + b, 0);
          if (wSum <= 0) {
            act[idToIdx.get(valid[0])!] = 1;
            return;
          }
          let r = rng.rand() * wSum;
          let picked = valid[valid.length - 1];
          for (let j = 0; j < valid.length; j++) {
            r -= weights[j];
            if (r <= 0) {
              picked = valid[j];
              break;
            }
          }
          act[idToIdx.get(picked)!] = 1;
        });

        for (let i = 0; i < nAll; i++) {
          const cid = cands[i].id;
          if (exclMembers.has(cid)) continue;
          if (rng.rand() < (entryProbs[cid] ?? 0.5)) act[i] = 1;
        }
      }

      // Compute Luce softmax strictly over active candidates (+ 'other' utility = 0)
      const activeIndices: number[] = [];
      let maxU = 0;
      const drawUtils = new Float64Array(nAll);
      for (let i = 0; i < nAll; i++) {
        if (!act[i]) continue;
        activeIndices.push(i);
        const u = hasExactDraws
          ? simData.u_draws![d][i]
          : cands[i].u_mean + cands[i].u_sd * rng.randn();
        drawUtils[i] = u;
        if (u > maxU) maxU = u;
      }

      if (activeIndices.length < 2) continue;

      let expSum = Math.exp(0 - maxU);
      const exps = new Float64Array(nAll);
      for (const i of activeIndices) {
        const e = Math.exp(drawUtils[i] - maxU);
        exps[i] = e;
        expSum += e;
      }

      // Apply exact posterior top-2 selection
      let best1 = activeIndices[0];
      let best2 = activeIndices[1];
      if (exps[best2] > exps[best1]) {
        const tmp = best1;
        best1 = best2;
        best2 = tmp;
      }
      for (const i of activeIndices) {
        const sh = exps[i] / expSum;
        activeCounts[i]++;
        sharesWhenActive[i].push(sh);
        if (i !== best1 && i !== best2) {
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

      const idA = cands[best1].id;
      const idB = cands[best2].id;
      const [c1, c2] = idA < idB ? [idA, idB] : [idB, idA];
      const pairInfo = simData.r2_pairs[`${c1}__${c2}`];
      const shC1 = pairInfo
        ? pairInfo.mean_share_c1 + pairInfo.sd_share_c1 * rng.randn()
        : 0.5 + 0.05 * rng.randn();
      const winnerId = shC1 >= 0.5 ? c1 : c2;
      winCounts[winnerId === idA ? best1 : best2]++;
    }

    return cands
      .map((c, i) => {
        const arr = sharesWhenActive[i];
        if (simMode === 'toggles' && !activeIds.has(c.id)) return null;
        if (arr.length === 0) {
          return {
            ...c,
            entryRate: 0,
            r1Median: 0,
            r1Q05: 0,
            r1Q95: 0,
            probR2: 0,
            probWin: 0,
          };
        }
        const sorted = [...arr].sort((a, b) => a - b);
        const m = sorted.length;
        return {
          ...c,
          entryRate: activeCounts[i] / nDraws,
          r1Median: sorted[Math.floor(m * 0.5)],
          r1Q05: sorted[Math.floor(m * 0.05)],
          r1Q95: sorted[Math.floor(m * 0.95)],
          probR2: r2Counts[i] / nDraws,
          probWin: winCounts[i] / nDraws,
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null)
      .sort((a, b) => b.probWin - a.probWin || b.probR2 - a.probR2 || b.r1Median - a.r1Median);
  }, [simData, activeIds, entryProbs, simMode, hasExactDraws]);

  return (
    <div className="card">
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'flex-start',
          flexWrap: 'wrap',
          gap: 12,
          marginBottom: 14,
        }}
      >
        <div>
          <h3 style={{ margin: 0, fontSize: 20 }}>Interactive &ldquo;What-If&rdquo; 2027 Ballot Simulator</h3>
          <p style={{ margin: '2px 0 0', fontSize: 13, color: 'var(--text-subtle)' }}>
            {hasExactDraws
              ? `Powered by ${simData.u_draws!.length} exact correlated PyMC posterior draws + hierarchical Round 2 matchups.`
              : 'Live Luce softmax + hierarchical Round 2 Monte Carlo simulation directly in your browser.'}
          </p>
        </div>

        <div style={{ display: 'flex', gap: 6 }}>
          <button
            type="button"
            className={`pill-toggle ${simMode === 'toggles' ? '' : 'off'}`}
            onClick={() => setSimMode('toggles')}
            style={simMode === 'toggles' ? { background: '#0f172a', color: '#fff', borderColor: '#0f172a' } : {}}
          >
            Ballot ON/OFF Toggles
          </button>
          <button
            type="button"
            className={`pill-toggle ${simMode === 'sliders' ? '' : 'off'}`}
            onClick={() => setSimMode('sliders')}
            style={simMode === 'sliders' ? { background: '#0f172a', color: '#fff', borderColor: '#0f172a' } : {}}
          >
            Entry Probability Sliders
          </button>
        </div>
      </div>

      {simMode === 'toggles' ? (
        <>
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
        </>
      ) : (
        <div style={{ marginBottom: 16 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
            <span style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>
              Adjust nomination/entry odds per candidate. Exclusive groups (RN, LFI, PS) automatically normalize inside each draw.
            </span>
            <button type="button" className="pill-toggle" style={{ background: 'var(--surface-muted)' }} onClick={resetSliders}>
              Reset to Model Priors
            </button>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))', gap: 10 }}>
            {simData.candidates.map((c) => {
              const val = entryProbs[c.id] ?? 0;
              return (
                <div
                  key={c.id}
                  style={{
                    border: '1px solid var(--border)',
                    borderRadius: 8,
                    padding: '8px 10px',
                    background: 'var(--surface-muted)',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12.5 }}>
                    <span style={{ fontWeight: 600, display: 'flex', alignItems: 'center', gap: 6 }}>
                      <span className="dot" style={{ background: c.color }} />
                      {c.name}
                    </span>
                    <span className="mono" style={{ fontWeight: 700 }}>{Math.round(val * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    step={5}
                    value={Math.round(val * 100)}
                    onChange={(e) => {
                      const pct = Number(e.target.value) / 100;
                      setEntryProbs((prev) => ({ ...prev, [c.id]: pct }));
                    }}
                    style={{ width: '100%', marginTop: 4 }}
                  />
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Live simulation results */}
      <div style={{ overflowX: 'auto' }}>
        <table>
          <thead>
            <tr>
              <th>Candidate</th>
              <th>Bloc</th>
              {simMode === 'sliders' && <th>Entry Rate</th>}
              <th>Cond. R1</th>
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
                {simMode === 'sliders' && (
                  <td className="mono" style={{ color: 'var(--text-muted)' }}>
                    {(r.entryRate * 100).toFixed(0)}%
                  </td>
                )}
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
