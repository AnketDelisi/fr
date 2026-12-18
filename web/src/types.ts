export interface BlocMeta {
  id: string;
  name: string;
  short_name: string;
  description: string;
  color: string;
  coalition: string;
}

export interface QuantileBand {
  median: number;
  q05: number;
  q25: number;
  q75: number;
  q95: number;
}

export interface TrajectoryPoint {
  date: string;
  is_forecast?: boolean;
  blocs: Record<string, QuantileBand>;
}

export interface Diagnostics {
  status: 'pass' | 'warn';
  max_rhat: number;
  min_ess_bulk: number;
  min_ess_tail: number;
  divergences: number;
  chains: number;
  draws_per_chain: number;
  total_draws: number;
}

export interface CohabitationProbs {
  aligned_majority: number;
  minority_government: number;
  cohabitation: number;
}

export interface DataProvenance {
  polls_source: string;
  n_live_polls: number;
  n_live_en?: number;
  n_live_fr?: number;
  n_seed_polls: number;
  n_blackout_filtered?: number;
  effectif_utile_weighted?: boolean;
  constituencies_source: string;
  incumbents_source?: string;
  n_r2_incumbents?: number;
  house_priors_source: string;
  ei_commune_calibrated: boolean;
  ei_n_communes?: number;
}

export interface CandidateMetaItem {
  id: string;
  name: string;
  party: string;
  bloc: string;
  color: string;
}

export interface CandidateTrajectoryPoint {
  date: string;
  is_forecast?: boolean;
  candidates: Record<string, { median: number; q05: number; q95: number }>;
}

export interface CandidatePollDot {
  poll_id: string;
  pollster: string;
  mid_date: string;
  fieldwork_end: string;
  sample_size: number;
  shares: Record<string, number>;
}

export interface SimulatorCandidate {
  id: string;
  name: string;
  party: string;
  bloc: string;
  color: string;
  u_mean: number;
  u_sd: number;
  entry_prob?: number;
  default_active: boolean;
}

export interface SimulatorPairEntry {
  c1: string;
  c2: string;
  n_polls: number;
  mean_share_c1: number;
  sd_share_c1: number;
}

export interface SimulatorData {
  generated_at: string;
  candidates: SimulatorCandidate[];
  r2_pairs: Record<string, SimulatorPairEntry>;
  n_draws?: number;
  u_draws?: number[][];
  entry_probs?: Record<string, number>;
  exclusive_groups?: Record<string, string[]>;
  vote_utile_mean?: number;
}

export interface LoeoCycleResult {
  year: number;
  r1_date: string;
  incumbent_bloc: string;
  incumbent_fund_pred: number;
  rmse_pp: number;
  mae_pp: number;
  brier_top2: number;
  brier_winner: number;
  log_loss: number;
  crps_pp: number;
  coverage_90: number;
  predicted_top2: string[];
  actual_top2: string[];
  top2_exact_hit: boolean;
  r2_winner: string;
  r2_winner_prob: number;
  r2_winner_correct: boolean;
}

export interface LoeoAggregate {
  n_cycles: number;
  years: number[];
  mean_rmse_pp: number;
  mean_mae_pp: number;
  mean_brier_top2: number;
  mean_brier_winner: number;
  mean_log_loss: number;
  mean_crps_pp: number;
  mean_coverage_90: number;
  top2_exact_hits: number;
  r2_winner_hits: number;
}

export interface BacktestData {
  generated_at: string;
  methodology: string;
  aggregate: LoeoAggregate;
  cycles: LoeoCycleResult[];
  backtest_2022_pollsters?: {
    election: string;
    r1_date: string;
    rmse_pp: number;
    mae_pp: number;
    mean_industry_bias_2022: Record<string, number>;
  };
}

export interface HistorySnapshot {
  date: string;
  generated_at: string;
  model_version: string;
  n_polls_total: number;
  top_candidate_id: string;
  top_candidate_name: string;
  top_candidate_prob_win: number;
  bloc_win_probs: Record<string, number>;
  leg_median_seats: Record<string, number>;
  cohabitation_prob: number;
}

export interface LatestPollSummary {
  poll_id: string;
  pollster: string;
  election: string;
  fieldwork_end: string;
  sample_size: number;
  effective_sample_size: number;
  summary: string;
  source: string;
}

export interface HistoryData {
  updated_at: string;
  n_snapshots: number;
  snapshots: HistorySnapshot[];
  latest_polls: LatestPollSummary[];
}

export interface CandidateForecast {
  id: string;
  name: string;
  party: string;
  bloc: string;
  color: string;
  ideology: number;
  entry_prob: number;
  n_polls_observed: number;
  polled_mean: number | null;
  cond_r1_median: number;
  cond_r1_q05: number;
  cond_r1_q95: number;
  uncond_r1_median: number;
  prob_first: number;
  prob_r2: number;
  prob_win: number;
}

export interface CandidatesData {
  generated_at: string;
  election_r1_date: string;
  n_candidates: number;
  n_draws: number;
  candidates: CandidateForecast[];
}

export interface SummaryData {
  generated_at: string;
  mode: string;
  model_version?: string;
  cycle: number;
  presidential_r1_date: string;
  legislative_r1_date: string;
  blocs: BlocMeta[];
  data_provenance?: DataProvenance;
  headline: {
    presidential_favorite: {
      bloc: string;
      name: string;
      color: string;
      prob_win: number;
      r1_median: number;
    };
    top_candidate?: CandidateForecast | null;
    legislative_largest_bloc: {
      bloc: string;
      name: string;
      color: string;
      median_seats: number;
      q05: number;
      q95: number;
      prob_289: number;
    };
    prob_hung_parliament: number;
    cohabitation_probabilities?: CohabitationProbs;
    mrp_active?: boolean;
    vote_utile_mean?: number;
    total_polls_used: number;
  };
  loeo_aggregate?: LoeoAggregate;
  diagnostics: {
    presidential: Diagnostics;
    r2_pair_model?: Diagnostics;
    legislative: Diagnostics;
  };
}

export interface PresidentialR1Summary extends QuantileBand {
  bloc: string;
  name: string;
  short_name: string;
  color: string;
  mean: number;
  prob_first: number;
  prob_r2: number;
  prob_win: number;
}

export interface PresidentialR2Matchup {
  candidate_a?: string;
  candidate_b?: string;
  bloc_a: string;
  bloc_b: string;
  n_r2_polls?: number;
  prob_matchup: number;
  prob_a_wins: number;
  prob_b_wins: number;
  a_share_median: number;
  a_share_q05: number;
  a_share_q95: number;
}

export interface ScenarioEffect {
  scenario: string;
  n_polls: number;
  effects_pp: Record<string, number>;
}

export interface ModeEffect {
  mode: string;
  n_polls: number;
  effects_pp: Record<string, number>;
}

export interface CrossBlocCorrelation {
  bloc_a: string;
  bloc_b: string;
  corr: number;
}

export interface PresidentialData {
  generated_at: string;
  election_r1_date: string;
  election_r2_date: string;
  n_polls: number;
  n_r2_polls?: number;
  latest_latent: TrajectoryPoint;
  trajectory: TrajectoryPoint[];
  candidate_meta?: CandidateMetaItem[];
  candidate_trajectory?: CandidateTrajectoryPoint[];
  candidate_polls?: CandidatePollDot[];
  fundamentals?: {
    shares: Record<string, number>;
    breakdown: Record<string, number>;
  };
  cross_bloc_correlations?: CrossBlocCorrelation[];
  scenario_effects?: ScenarioEffect[];
  mode_effects?: ModeEffect[];
  transfer_summary?: {
    jointly_estimated: boolean;
    fr_strength_mean: number;
    r2_temp_mean: number;
    r2_rn_shift_mean: number;
  };
  r1_summary: PresidentialR1Summary[];
  r2_matchups: PresidentialR2Matchup[];
  diagnostics: Diagnostics;
}

export interface SeatSummary {
  bloc: string;
  name: string;
  short_name: string;
  color: string;
  coalition: string;
  mean: number;
  median: number;
  q05: number;
  q25: number;
  q75: number;
  q95: number;
  prob_abs_majority: number;
  prob_rel_majority: number;
}

export interface CoalitionSummary {
  id: string;
  name: string;
  median_seats: number;
  q05: number;
  q95: number;
  prob_289: number;
}

export interface ConditionalPresidentScenario {
  president_bloc: string;
  president_name: string;
  color: string;
  win_prob: number;
  prob_aligned_majority: number;
  prob_cohabitation: number;
  seats: {
    bloc: string;
    short_name: string;
    color: string;
    median: number;
    q05: number;
    q95: number;
  }[];
}

export interface HistogramBin {
  seats: number;
  range?: string;
  prob: number;
}

export interface DepartementForecast {
  dept_code: string;
  dept_name: string;
  region: string;
  total_seats: number;
  leading_bloc: string;
  expected_seats: Record<string, number>;
}

export interface LegislativeData {
  generated_at: string;
  election_r1_date: string;
  election_r2_date: string;
  n_polls: number;
  latest_latent: TrajectoryPoint;
  trajectory: TrajectoryPoint[];
  diagnostics: Diagnostics;
  total_seats: number;
  majority_threshold: number;
  cohabitation_probabilities?: CohabitationProbs;
  conditional_by_president?: ConditionalPresidentScenario[];
  mean_coattail_alr?: number;
  mrp_status?: {
    mrp_active: boolean;
    blend_weight: number;
    n_crosstab_rows: number;
    subgroups_used: string[];
  };
  seat_summary: SeatSummary[];
  coalitions: CoalitionSummary[];
  histograms: Record<string, HistogramBin[]>;
  round2_structure: {
    avg_r1_outright_wins: number;
    avg_duels: number;
    avg_triangulaires: number;
    avg_quadrangulaires: number;
    mean_turnout_r1?: number;
    mean_desistement_rate?: number;
  };
  departements: DepartementForecast[];
}

export interface HouseEffectQuantile {
  mean_pp: number;
  median_pp: number;
  q05_pp: number;
  q95_pp: number;
}

export interface PollsterHouseEffect {
  pollster: string;
  n_polls: number;
  tau_mean_pp: number;
  effects: Record<string, HouseEffectQuantile>;
}

export interface HouseEffectsData {
  generated_at: string;
  presidential: {
    house_effects: PollsterHouseEffect[];
    pollster_tau: { pollster: string; tau_mean_pp: number; n_polls: number }[];
  };
  legislative: {
    house_effects: PollsterHouseEffect[];
    pollster_tau: { pollster: string; tau_mean_pp: number; n_polls: number }[];
  };
  backtest_2022: {
    election: string;
    r1_date: string;
    rmse_pp: number;
    mae_pp: number;
    mean_industry_bias_2022: Record<string, number>;
  };
}

export interface PollRecord {
  poll_id: string;
  election: string;
  pollster: string;
  fieldwork_start: string;
  fieldwork_end: string;
  mid_date: string;
  sample_size: number;
  mode?: string;
  scenario?: string;
  source: string;
  raw: Record<string, number>;
  adjusted: Record<string, number>;
}

export interface PollsData {
  generated_at: string;
  presidential_r1: PollRecord[];
  legislative_r1: PollRecord[];
}
