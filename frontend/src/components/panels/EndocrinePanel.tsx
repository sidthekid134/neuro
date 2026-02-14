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
  const modulatedEntropy = endocrine?.modulated_entropy_threshold ?? 1.0;
  const ssmGate = endocrine?.ssm_gate_modifier ?? 0;
  const identityPerm = endocrine?.identity_permeability ?? 0;
  
  const baseTemp = endocrine?.base_temperature ?? 0.7;
  const baseEntropy = endocrine?.base_entropy_threshold ?? 1.0;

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
          tooltip="Curiosity / SSM Gating. High D_t forces the SSM gate open for novel information."
        />
        <HormoneBar
          label="Cortisol"
          value={cortisol}
          color="cortisol"
          tooltip="Stress / Rigidity. Forces System 1 adherence and reduces exploration."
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
          tooltip="Trust / Identity Permeability. High O_t allows core identity modification."
        />
      </div>

      {/* Valence */}
      <div className="mt-3 pt-3 border-t border-[var(--border)]">
        <span className="text-[9px] uppercase tracking-[1.2px] text-[var(--text-muted)] opacity-70">
          Last Valence
        </span>
        <ValenceGauge
          value={lastValence}
          tooltip="Emotional Valence (-1 to +1). Positive = Reward. Negative = Aversion."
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
            tooltip="Exploration vs Exploitation. Modulated by Dopamine (↑) and Cortisol (↓)."
          />
          <ModulatedParam
            label="Entropy Threshold"
            value={modulatedEntropy}
            baseValue={baseEntropy}
            tooltip="Transformer Activation Limit. Dopamine lowers this (curious), Cortisol raises it (rigid)."
          />
          <ModulatedParam
            label="SSM Gate"
            value={ssmGate}
            baseValue={0.0}
            format={(v) => v.toFixed(2)}
            tooltip="SSM Input Gate Openness. Controlled by Dopamine."
          />
          <ModulatedParam
            label="Identity Perm."
            value={identityPerm}
            baseValue={0.0}
            format={(v) => v.toFixed(2)}
            tooltip="Identity Permeability. Controlled by Oxytocin."
          />
        </div>
      </div>
    </Panel>
  );
}
