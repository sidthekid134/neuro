import { Panel } from '../ui/Panel';
import { Metric } from '../ui/Metric';
import { AlphaGauge } from '../ui/AlphaGauge';
import type { HybridEngineStatus, SSMStatus } from '../../types';

interface HybridEnginePanelProps {
  hybridEngine: HybridEngineStatus;
  ssm: SSMStatus;
}

export function HybridEnginePanel({ hybridEngine, ssm }: HybridEnginePanelProps) {
  // Safe defaults
  const em = hybridEngine?.entropy_monitor;
  const gating = hybridEngine?.gating;
  const ssmState = ssm?.state_manager;
  const proprio = ssm?.proprioception;
  
  const alpha = em?.alpha ?? 0;
  const transformerRate = gating?.system2_activation_rate ?? 0;
  const ssmGens = gating?.system1_generations ?? 0;
  const transformerGens = gating?.system2_generations ?? 0;
  
  const saturation = ssmState?.saturation ?? 0;
  const gateOpenness = ssmState?.gate_openness ?? 0;
  
  const getBadge = () => {
    if (alpha > 0.8) {
      return { text: 'TRANSFORMER', variant: 'warning' as const }; // Orange
    }
    if (alpha > 0.3) {
      return { text: 'HYBRID', variant: 'purple' as const };
    }
    return { text: 'SSM ONLY', variant: 'cyan' as const };
  };

  return (
    <Panel title="Hybrid Engine (Mark IV)" badge={getBadge()}>
      <div className="grid grid-cols-2 gap-3 mb-3">
        <Metric
          label="Alpha (Gating)"
          value={alpha.toFixed(3)}
          tooltip="Gating scalar α (0-1). 0=SSM Stream, 1=Transformer Stream. Driven by Entropy and Dopamine."
          size="md"
        />
        <Metric
          label="SSM Saturation"
          value={saturation.toFixed(1)}
          tooltip={`State Magnitude. Feeling: ${proprio?.ssm_saturation_feeling ?? 'normal'}`}
          size="md"
        />
        <Metric
          label="Gate Openness"
          value={gateOpenness.toFixed(2)}
          tooltip="SSM Input Gate. High Dopamine opens the gate for plasticity."
          size="sm"
        />
        <Metric
          label="Transformer Rate"
          value={`${(transformerRate * 100).toFixed(1)}%`}
          tooltip="Percentage of tokens requiring System 2 reasoning."
          size="sm"
        />
      </div>

      <AlphaGauge alpha={alpha} />

      <div className="mt-3 pt-3 border-t border-[var(--border)]">
        <div className="grid grid-cols-2 gap-3">
          <div className="text-[10px] text-[var(--text-muted)]">
            <span className="text-cyan-400 font-semibold">{ssmGens}</span> SSM tokens
          </div>
          <div className="text-[10px] text-[var(--text-muted)]">
            <span className="text-orange-400 font-semibold">{transformerGens}</span> Transformer tokens
          </div>
        </div>
        
        {proprio?.transformer_latency_feeling === 'groggy' && (
          <div className="mt-2 text-[10px] text-red-400 font-mono animate-pulse">
            ⚠ FEELING GROGGY (High Latency)
          </div>
        )}
      </div>
    </Panel>
  );
}
