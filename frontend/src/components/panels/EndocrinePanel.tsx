import { Panel } from '../ui/Panel';
import { HormoneBar } from '../ui/HormoneBar';
import { ValenceGauge } from '../ui/ValenceGauge';
import { ModulatedParam } from '../ui/ModulatedParam';
import type { EndocrineStatus } from '../../types';

interface EndocrinePanelProps {
  endocrine: EndocrineStatus;
}

export function EndocrinePanel({ endocrine }: EndocrinePanelProps) {
  // Safe defaults
  const dopamine = endocrine?.dopamine ?? 0;
  const cortisol = endocrine?.cortisol ?? 0;
  const serotonin = endocrine?.serotonin ?? 0.5;
  const oxytocin = endocrine?.oxytocin ?? 0;
  const lastValence = endocrine?.last_valence ?? 0;
  const modulatedTemp = endocrine?.modulated_temperature ?? 0.7;
  const modulatedEntropy = endocrine?.modulated_entropy_threshold ?? 2.0;
  const modulatedKL = endocrine?.modulated_kl_penalty ?? 0.1;
  const memorabilityMod = endocrine?.memorability_modifier ?? 1.0;
  
  const baseTemp = endocrine?.base_temperature ?? 0.7;
  const baseEntropy = endocrine?.base_entropy_threshold ?? 2.0;
  const baseKL = endocrine?.base_kl_penalty ?? 0.1;

  const getBadge = () => {
    if (dopamine > 0.4) {
      return { text: 'CURIOUS', variant: 'cyan' as const };
    }
    if (cortisol > 0.4) {
      return { text: 'STRESSED', variant: 'danger' as const };
    }
    if (oxytocin > 0.4) {
      return { text: 'TRUSTING', variant: 'purple' as const };
    }
    if (serotonin > 0.65) {
      return { text: 'CONFIDENT', variant: 'success' as const };
    }
    if (serotonin < 0.35) {
      return { text: 'GUARDED', variant: 'warning' as const };
    }
    return { text: 'BASELINE', variant: 'cyan' as const };
  };

  return (
    <Panel title="Endocrine System (SNV)" badge={getBadge()}>
      {/* Hormone Bars */}
      <div className="space-y-0.5">
        <HormoneBar
          label="Dopamine"
          value={dopamine}
          color="dopamine"
          tooltip="Curiosity / Reward Prediction. Increases Temperature (exploration) and lowers Entropy Threshold."
        />
        <HormoneBar
          label="Cortisol"
          value={cortisol}
          color="cortisol"
          tooltip="Stress / Alertness. Decreases Temperature (exploitation) and forces rigid System 1 adherence."
        />
        <HormoneBar
          label="Serotonin"
          value={serotonin}
          color="serotonin"
          tooltip="Satiety / Stability. Modulates satisfaction. Opponent to Dopamine."
        />
        <HormoneBar
          label="Oxytocin"
          value={oxytocin}
          color="oxytocin"
          tooltip="Trust / Plasticity. Relaxes Ego Barrier (lowers KL penalty). Opponent to Cortisol."
        />
      </div>

      {/* Valence */}
      <div className="mt-3 pt-3 border-t border-[var(--border)]">
        <span className="text-[9px] uppercase tracking-[1.2px] text-[var(--text-muted)] opacity-70">
          Last Valence
        </span>
        <ValenceGauge
          value={lastValence}
          tooltip="Emotional Valence (-1 to +1). Positive = Reward (strengthens weights). Negative = Aversion (creates orthogonal 'trauma' barriers). Determines HOW memories are stored, not IF."
        />
      </div>

      {/* Modulated Parameters */}
      <div className="mt-3 pt-3 border-t border-[var(--border)]">
        <span className="text-[9px] uppercase tracking-[1.2px] text-[var(--text-muted)] opacity-70 mb-1.5 block">
          Modulated Parameters
        </span>
        <div className="grid grid-cols-2 gap-3">
          <ModulatedParam
            label="Temperature"
            value={modulatedTemp}
            baseValue={baseTemp}
          tooltip="Exploration vs Exploitation. Modulated by Dopamine (↑ higher) and Cortisol (↓ lower)."
        />
        <ModulatedParam
          label="Entropy Threshold"
          value={modulatedEntropy}
          baseValue={baseEntropy}
          tooltip="Uncertainty limit. Dopamine lowers this (curious), Cortisol raises it (rigid)."
        />
        <ModulatedParam
          label="KL Penalty"
          value={modulatedKL}
          baseValue={baseKL}
          format={(v) => v.toFixed(3)}
          tooltip="Ego Boundary strength. Modulated by Oxytocin: high oxytocin = flexible (trust)."
        />
        <ModulatedParam
          label="Memory Gate"
          value={memorabilityMod}
            baseValue={1.0}
            format={(v) => `${v.toFixed(2)}x`}
            tooltip="Consolidation Multiplier. Scales the probability of an event moving from Short-Term to Long-Term memory. Emotional intensity amplifies this."
            invertDirection
          />
        </div>
      </div>
    </Panel>
  );
}
