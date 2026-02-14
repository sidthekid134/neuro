import { Panel } from '../ui/Panel';
import { Metric } from '../ui/Metric';
import { AlphaGauge } from '../ui/AlphaGauge';
import type { DualProcessStatus } from '../../types';

interface DualProcessPanelProps {
  dualProcess: DualProcessStatus;
}

export function DualProcessPanel({ dualProcess }: DualProcessPanelProps) {
  // Safe defaults
  const em = dualProcess?.entropy_monitor;
  const gating = dualProcess?.gating;
  
  const alpha = em?.alpha ?? 0;
  const meanEntropy = em?.mean_entropy ?? 0;
  const s2Rate = gating?.system2_activation_rate ?? 0;
  const s1Gens = gating?.system1_generations ?? 0;
  const s2Gens = gating?.system2_generations ?? 0;
  
  const getBadge = () => {
    if (alpha > 0.3) {
      return { text: 'S2 ACTIVE', variant: 'purple' as const };
    }
    return { text: 'S1', variant: 'cyan' as const };
  };

  return (
    <Panel title="Dual Process" badge={getBadge()}>
      <div className="grid grid-cols-2 gap-3 mb-3">
        <Metric
          label="Alpha (S2 Weight)"
          value={alpha.toFixed(3)}
          tooltip="Gating scalar α (0-1). The 'Thalamus Proxy'. At α≈0 the model acts on habit (System 1). At α≈1 the Inner Monologue overrides habit (System 2). Derived dynamically from entropy."
          size="md"
        />
        <Metric
          label="Entropy"
          value={meanEntropy.toFixed(3)}
          tooltip="Current uncertainty level (Shannon entropy). High entropy indicates confusion and triggers 'Queasiness' signal that drives plasticity and System 2 activation."
          size="md"
        />
        <Metric
          label="S2 Rate"
          value={`${(s2Rate * 100).toFixed(1)}%`}
          tooltip="Percentage of recent inference steps where System 2 (Inner Monologue) was active. Higher rates mean more reflective processing."
          size="sm"
        />
      </div>

      <AlphaGauge alpha={alpha} />

      <div className="mt-3 pt-3 border-t border-[var(--border)]">
        <div className="grid grid-cols-2 gap-3">
          <div className="text-[10px] text-[var(--text-muted)]">
            <span className="text-cyan-400 font-semibold">{s1Gens}</span> S1 generations
          </div>
          <div className="text-[10px] text-[var(--text-muted)]">
            <span className="text-purple-400 font-semibold">{s2Gens}</span> S2 generations
          </div>
        </div>
      </div>
    </Panel>
  );
}
