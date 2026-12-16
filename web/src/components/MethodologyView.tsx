import React from 'react';
import { HouseEffectsData, SummaryData } from '../types';

interface MethodologyViewProps {
  summary: SummaryData;
  houseData: HouseEffectsData;
}

export const MethodologyView: React.FC<MethodologyViewProps> = ({ summary, houseData }) => {
  const presDiag = summary.diagnostics.presidential;
  const legDiag = summary.diagnostics.legislative;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <div className="grid-2">
        <div className="card">
          <h3 style={{ margin: '0 0 8px', fontSize: 19 }}>Bayesian State-Space Model (PyMC)</h3>
          <p style={{ margin: '0 0 10px', fontSize: 14, color: 'var(--text-muted)' }}>
            Public opinion across France&apos;s 8 canonical political blocs is modeled on a weekly grid using a
            non-centered Gaussian random walk in Additive Log-Ratio (ALR) coordinates anchored to the reference bloc,
            ensuring latent vote shares always remain strictly on the simplex (summing to 100%).
          </p>
          <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13.5, color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: 6 }}>
            <li>
              <strong>Zero-Sum House Effects:</strong> Each pollster receives a latent bias vector constrained by{' '}
              <code>ZeroSumNormal</code> so industry-wide bias averages to zero while isolating systematic leans.
            </li>
            <li>
              <strong>Overdispersion &amp; Robust Likelihood:</strong> Observation error combines binomial sampling variance{' '}
              <code>p(1-p)/n</code> with pollster-specific non-sampling variance <code>τ²</code> inside a{' '}
              <code>StudentT(ν=7)</code> likelihood to resist outlier polls.
            </li>
            <li>
              <strong>Presidential R2 Transfers:</strong> Top-2 finalists from each posterior draw face an uncertainty-aware{' '}
              <em>report de voix</em> matrix incorporating ideological distance, abstention, and{' '}
              <em>Front Républicain</em> anti-RN/REC transfer rates.
            </li>
            <li>
              <strong>577-Seat Legislative Simulator:</strong> Applies national posterior swings, département shocks,
              constituency variance, the <strong>12.5% inscrits</strong> qualification threshold, and probabilistic{' '}
              <em>désistements</em> in triangulaires.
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
                { label: 'Presidential R1', d: presDiag },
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
              calibrates our national systematic error term.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
