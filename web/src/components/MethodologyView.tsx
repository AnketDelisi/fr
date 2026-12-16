import React from 'react';
import { HouseEffectsData, LegislativeData, SummaryData } from '../types';

interface MethodologyViewProps {
  summary: SummaryData;
  houseData: HouseEffectsData;
  legislative?: LegislativeData;
}

export const MethodologyView: React.FC<MethodologyViewProps> = ({ summary, houseData, legislative }) => {
  const presDiag = summary.diagnostics.presidential;
  const legDiag = summary.diagnostics.legislative;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <div className="grid-2">
        <div className="card">
          <h3 style={{ margin: '0 0 8px', fontSize: 19 }}>
            Bayesian Architecture ({summary.model_version ?? 'v2'})
          </h3>
          <p style={{ margin: '0 0 10px', fontSize: 14, color: 'var(--text-muted)' }}>
            Public opinion across France&apos;s 8 canonical blocs evolves on a bi-weekly Additive Log-Ratio (ALR)
            simplex grid anchored to Election Day fundamentals via a correlated reverse random walk.
          </p>
          <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13.5, color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: 6 }}>
            <li>
              <strong>Fundamentals + Reverse Random Walk:</strong> Election Day latent vote share is anchored by
              French macro indicators (inflation, unemployment, GDP growth, executive approval, and two-term fatigue).
            </li>
            <li>
              <strong>Correlated LKJ Simplex Dynamics:</strong> An <code>LKJCholeskyCov</code> prior learns cross-bloc
              co-movements (e.g. RN ↔ LR/REC and LFI ↔ PS-Écolos), paired with multivariate Student-t (ν=5) polling error.
            </li>
            <li>
              <strong>Hierarchical Bias Decomposition:</strong> Separates pollster house effects (partially pooled with
              2017/2022/2024 historical errors), candidate-within-bloc scenario effects, methodology/mode shifts, and{' '}
              <code>tau_pollster</code> overdispersion.
            </li>
            <li>
              <strong>Joint R1 + R2 Likelihood:</strong> Presidential Round 2 head-to-head matchup polls are fitted
              simultaneously with Round 1 polls to estimate <em>report de voix</em> transfers from data.
            </li>
            <li>
              <strong>Coupled 577-Seat Simulation:</strong> Endogenous constituency turnout drives the 12.5%{' '}
              <em>inscrits</em> rule, paired with correlated coalition-pact <em>désistements</em>, ecological-inference R2
              transfers, Presidential coattails, and optional INSEE Dynamic MRP (
              <strong>{legislative?.mrp_status?.mrp_active ? 'Active' : 'Inactive'}</strong>).
            </li>
          </ul>
        </div>

        <div className="card">
          <h3 style={{ margin: '0 0 8px', fontSize: 19 }}>MCMC Sampler Diagnostics &amp; 2022 Backtest</h3>
          <p style={{ margin: '0 0 14px', fontSize: 13, color: 'var(--text-subtle)' }}>
            Generated <code>{summary.generated_at}</code> in <code>{summary.mode}</code> mode.
          </p>

          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Status</th>
                <th>Max R̂</th>
                <th>Min ESS (Bulk)</th>
                <th>Divergences</th>
                <th>Draws</th>
              </tr>
            </thead>
            <tbody>
              {[
                { label: 'Presidential R1+R2', d: presDiag },
                { label: 'Legislative R1', d: legDiag },
              ].map((row) => (
                <tr key={row.label}>
                  <td style={{ fontWeight: 600 }}>{row.label}</td>
                  <td>
                    <span className={`badge ${row.d.status === 'pass' ? 'badge-pass' : 'badge-warn'}`}>
                      {row.d.status.toUpperCase()}
                    </span>
                  </td>
                  <td className="mono">{row.d.max_rhat}</td>
                  <td className="mono">{row.d.min_ess_bulk}</td>
                  <td className="mono">{row.d.divergences}</td>
                  <td className="mono">{row.d.total_draws}</td>
                </tr>
              ))}
            </tbody>
          </table>

          <div
            style={{
              marginTop: 16,
              padding: 14,
              borderRadius: 10,
              background: 'var(--surface-muted)',
              fontSize: 13.5,
            }}
          >
            <div style={{ fontWeight: 600, marginBottom: 4 }}>2022 Presidential Calibration Backtest</div>
            <div style={{ color: 'var(--text-muted)' }}>
              Final-week 2022 polls vs official Ministère de l&apos;Intérieur Round 1 results:{' '}
              <strong className="mono">RMSE {houseData.backtest_2022.rmse_pp} pp</strong> ·{' '}
              <strong className="mono">MAE {houseData.backtest_2022.mae_pp} pp</strong>. This historical variance
              calibrates our multivariate Student-t national error scale.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
