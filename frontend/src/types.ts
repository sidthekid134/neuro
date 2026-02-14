// ─── Status Types ───────────────────────────────────────────────────────────

export interface OrganismState {
  running: boolean;
  generating_response: boolean;
  last_activity_time: number;
  startup_time: number | null;
  uptime_seconds: number;
}

export interface HomeostasisStatus {
  status: 'NORMAL' | 'TIRED' | 'CRITICAL' | 'ABUNDANCE';
  metabolic_load: number;
  glucose: number;
  recent_perplexity: number;
  token_count: number;
  daydreaming: boolean; // Mark IV
}

export interface EndocrineStatus {
  dopamine: number;
  cortisol: number;
  serotonin: number;
  oxytocin: number;
  last_valence: number;
  modulated_temperature: number;
  modulated_entropy_threshold: number;
  modulated_kl_penalty: number;
  memorability_modifier: number;
  base_temperature: number;
  base_entropy_threshold: number;
  base_kl_penalty: number;
  ssm_gate_modifier: number; // Mark IV
  identity_permeability: number; // Mark IV
}

export interface EntropyMonitorStatus {
  alpha: number;
  mean_entropy: number;
  samples: number;
  threshold: number;
}

export interface GatingStatus {
  system2_activation_rate: number;
  total_activations: number;
  system2_generations: number;
  system1_generations: number;
  total_cost: number; // Mark IV
}

export interface SSMStateManagerStatus {
  saturation: number;
  gate_openness: number;
  state_dim: number;
}

export interface ProprioceptionStatus {
  ssm_saturation_feeling: 'normal' | 'overwhelmed';
  transformer_latency_feeling: 'normal' | 'groggy';
  transformer_latency_ms: number;
  ssm_saturation: number;
}

export interface SSMStatus {
  state_manager: SSMStateManagerStatus;
  proprioception: ProprioceptionStatus;
}

export interface HybridEngineStatus {
  entropy_monitor: EntropyMonitorStatus;
  ssm_stream: any; // Stats from SSM stream
  transformer_stream: any; // Stats from Transformer stream
  gating: GatingStatus;
}

export interface KalmanDamperStatus {
  current_confidence: number;
  learn_count: number;
  reject_count: number;
  base_lr: number;
}

export interface DiscoveryStatus {
  total_discoveries: number;
  internal: number;
  social: number;
  external: number;
}

export interface GradientSensorStatus {
  running_grad_average: number;
  samples: number;
  trauma_threshold: number;
}

export interface SensationStatus {
  gradient_sensor: GradientSensorStatus;
  kalman_damper: KalmanDamperStatus;
  discovery: DiscoveryStatus;
}

export interface EgoStatus {
  last_kl: number;
  penalty_count: number;
  check_count: number;
  kl_penalty_weight: number;
  kl_max_divergence: number;
  immune_rejections: number;
}

export interface TraumaStatus {
  total_fractures: number;
  unintegrated: number;
  integrated: number;
}

export interface MemoryStatus {
  episodes: number;
}

export interface TTTStatus {
  updates_this_conversation: number;
  total_updates: number;
  enabled: boolean;
}

export interface ShadowThreadStatus {
  running: boolean;
  triad_updates: number; // Mark IV
  denoising_events: number; // Mark IV
  projector_loss: number; // Mark IV
  dreams_generated: number;
  traumas_healed: number;
}

export interface PlasticityStatus {
  ttt: TTTStatus;
  shadow: ShadowThreadStatus;
}

export interface UserModelStatus {
  current_state: string;
  goal_state: string;
  tau: number;
}

export interface ChronoStatus {
  subjective_time_rate: number;
  prediction_horizon: number;
  entropy_clock: number;
}

export interface SystemStatus {
  state: OrganismState;
  homeostasis: HomeostasisStatus;
  endocrine: EndocrineStatus;
  hybrid_engine: HybridEngineStatus; // Replaces dual_process
  ssm: SSMStatus; // Mark IV
  sensation: SensationStatus;
  ego: EgoStatus;
  trauma: TraumaStatus;
  memory: MemoryStatus;
  plasticity: PlasticityStatus;
  user_model: UserModelStatus;
  chrono: ChronoStatus;
  // Legacy support for older panels if needed
  dual_process?: HybridEngineStatus; 
}

// ─── Interaction Types ──────────────────────────────────────────────────────

export interface GradientTopology {
  deficit_type: 'none' | 'factual' | 'contextual';
  total_norm: number;
  is_trauma: boolean;
}

export interface KalmanResult {
  gain: number;
  confidence: number;
  should_learn: boolean;
}

export interface DiscoveryResult {
  mode: 'none' | 'internal' | 'social' | 'external';
  question: string | null;
}

export interface InteractionMetadata {
  response: string;
  tokens_generated: number;
  avg_alpha: number;
  transformer_activations: number; // Replaces system2_activations
  avg_entropy: number;
  tau: number; // Mark IV
  thought_vectors_used: number; // Mark IV
  ssm_saturation: number; // Mark IV
  proprioception: ProprioceptionStatus; // Mark IV
  gradient_topology: GradientTopology;
  kalman: KalmanResult;
  discovery: DiscoveryResult;
  homeostasis: HomeostasisStatus;
  endocrine: EndocrineStatus;
  valence: number;
  episode_id: string;
  salience: number;
  memorability: number;
  // Legacy support
  system2_activations?: number;
}

// ─── Message Types ──────────────────────────────────────────────────────────

export interface ChatMessage {
  role: 'user' | 'assistant' | 'system';
  content: string;
  metadata?: InteractionMetadata;
  timestamp?: number;
}

export interface WebSocketMessage {
  type: 'status' | 'history' | 'interaction' | 'generating' | 'ego' | 'feedback' | 'new_conversation' | 'error';
  data: any;
  timestamp: number;
}

// ─── Component Props ────────────────────────────────────────────────────────

export interface PanelProps {
  title: string;
  badge?: {
    text: string;
    variant: 'success' | 'warning' | 'danger' | 'info' | 'purple';
  };
  children: React.ReactNode;
  className?: string;
  active?: boolean;
}

export interface MetricProps {
  label: string;
  value: string | number;
  tooltip?: string;
  size?: 'sm' | 'md' | 'lg';
  className?: string;
}

export interface BarProps {
  value: number;
  max?: number;
  color?: string;
  className?: string;
  glow?: boolean;
}

export interface HormoneBarProps {
  label: string;
  value: number;
  color: 'dopamine' | 'norepinephrine' | 'serotonin' | 'cortisol' | 'oxytocin';
  tooltip?: string;
}

export interface TooltipChipProps {
  text: string;
  variant?: 'default' | 'highlight' | 'warning' | 'danger' | 'dopamine' | 'norepinephrine' | 'serotonin' | 'valence-pos' | 'valence-neg';
  tooltip?: string;
}
