import { Panel } from '../ui/Panel';
import { Metric } from '../ui/Metric';
import type { ShadowThreadStatus } from '../../types';

interface ShadowThreadPanelProps {
  shadow: ShadowThreadStatus;
}

export function ShadowThreadPanel({ shadow }: ShadowThreadPanelProps) {
  // Safe defaults
  const running = shadow?.running ?? false;
  const totalReplays = shadow?.total_replays ?? 0;
  const totalUpdates = shadow?.total_updates ?? 0;
  const dreamsGenerated = shadow?.dreams_generated ?? 0;
  const traumasHealed = shadow?.traumas_healed ?? 0;

  return (
    <Panel 
      title="Shadow Thread" 
      badge={{ text: running ? 'ACTIVE' : 'PAUSED', variant: running ? 'success' : 'warning' }}
    >
      <div className="grid grid-cols-2 gap-3">
        <Metric
          label="Replays"
          value={totalReplays}
          tooltip="Total episodic memories replayed for consolidation."
          size="md"
        />
        <Metric
          label="Online Updates"
          value={totalUpdates}
          tooltip="Gradient updates applied to LoRA adapters from replayed memories."
          size="md"
        />
        <Metric
          label="Dreams"
          value={dreamsGenerated}
          tooltip="Synthetic variations generated for generalization."
          size="md"
        />
        <Metric
          label="Traumas Healed"
          value={traumasHealed}
          tooltip="Orthogonal trauma adapters reintegrated into the main manifold."
          size="md"
        />
      </div>
    </Panel>
  );
}
