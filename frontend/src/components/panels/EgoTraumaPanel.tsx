import { Panel } from '../ui/Panel';
import { Metric } from '../ui/Metric';
import { ProgressBar } from '../ui/ProgressBar';
import type { EgoStatus, TraumaStatus, InteractionMetadata } from '../../types';
import { clsx } from 'clsx';

interface EgoTraumaPanelProps {
  ego: EgoStatus;
  trauma: TraumaStatus;
  lastInteraction: InteractionMetadata | null;
}

export function EgoTraumaPanel({ ego, trauma, lastInteraction }: EgoTraumaPanelProps) {
  const isTrauma = lastInteraction?.gradient_topology?.is_trauma || false;
  
  // Safe defaults
  const lastKl = ego?.last_kl ?? 0;
  const klMaxDiv = ego?.kl_max_divergence ?? 1.0;
  const klPenaltyWeight = ego?.kl_penalty_weight ?? 0.1;
  const penaltyCount = ego?.penalty_count ?? 0;
  const totalFractures = trauma?.total_fractures ?? 0;
  const unintegrated = trauma?.unintegrated ?? 0;
  const integrated = trauma?.integrated ?? 0;
  
  const getBadge = () => {
    if (isTrauma) {
      return { text: 'TRAUMA', variant: 'danger' as const };
    }
    const klPercent = (lastKl / klMaxDiv) * 100;
    if (klPercent > 70) {
      return { text: 'DRIFTING', variant: 'warning' as const };
    }
    return { text: 'STABLE', variant: 'success' as const };
  };

  const klPercent = Math.min(100, (lastKl / klMaxDiv) * 100);
  const klColor = klPercent < 40 ? 'var(--green)' : klPercent < 70 ? 'var(--yellow)' : 'var(--red)';

  return (
    <Panel 
      title="Ego & Trauma" 
      badge={getBadge()}
      className={clsx(isTrauma && 'animate-trauma')}
    >
      <div className="grid grid-cols-2 gap-3">
        <div className="space-y-1">
          <Metric
            label="KL Divergence"
            value={lastKl.toFixed(4)}
            tooltip="Identity Drift. Distance between current weights and original pre-trained 'Constitution'. High divergence triggers the Ego Snap mechanism to preserve identity."
            size="md"
          />
          <ProgressBar
            value={klPercent}
            max={100}
            color={klColor}
            height="sm"
            glow={klPercent > 70}
          />
        </div>
        <Metric
          label="KL Penalty Weight"
          value={klPenaltyWeight.toFixed(3)}
          tooltip="Ego Strength. How hard the model fights to stay true to its original self. Modulated by Serotonin levels. Higher = more rigid identity."
          size="sm"
        />
        <Metric
          label="Penalty Count"
          value={penaltyCount}
          tooltip="Ego Snaps. Number of times the model was forced to revert weights due to excessive identity drift beyond KL threshold."
          size="md"
        />
        <Metric
          label="Fractures"
          value={totalFractures}
          tooltip="Trauma Events. Number of times gradient spikes caused 'Manifold Fractures' - inputs so surprising they trigger orthogonal subspace isolation (O-LoRA)."
          size="md"
        />
      </div>

      <div className="mt-3 pt-3 border-t border-[var(--border)]">
        <div className="grid grid-cols-2 gap-3">
          <Metric
          label="Unintegrated Trauma"
          value={unintegrated}
          tooltip="Pending Trauma. Dissociated adapters waiting to be integrated by the Shadow Thread. These are 'walled off' in orthogonal subspaces."
          size="sm"
        />
        <Metric
          label="Integrated"
          value={integrated}
          tooltip="Successfully integrated traumas. Through gradient interpolation, the steep edges were smoothed back into the main manifold."
          size="sm"
        />
        </div>
      </div>
    </Panel>
  );
}
