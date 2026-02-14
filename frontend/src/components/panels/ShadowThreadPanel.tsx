import { Panel } from '../ui/Panel';
import { Metric } from '../ui/Metric';
import type { ShadowThreadStatus } from '../../types';

interface ShadowThreadPanelProps {
  shadow: ShadowThreadStatus;
}

export function ShadowThreadPanel({ shadow }: ShadowThreadPanelProps) {
  // Safe defaults
  const running = shadow?.running ?? false;
  const triadUpdates = shadow?.triad_updates ?? 0;
  const denoisingEvents = shadow?.denoising_events ?? 0;
  const projectorLoss = shadow?.projector_loss ?? 0;
  const dreamsGenerated = shadow?.dreams_generated ?? 0;

  return (
    <Panel 
      title="Shadow Thread" 
      badge={{ text: running ? 'LEARNING' : 'PAUSED', variant: running ? 'success' : 'warning' }}
    >
      <div className="grid grid-cols-2 gap-3">
        <Metric
          label="Triad Updates"
          value={triadUpdates}
          tooltip="Input -> Monologue -> Output training steps."
          size="md"
        />
        <Metric
          label="Projector Loss"
          value={projectorLoss.toFixed(4)}
          tooltip="SSM <-> Transformer alignment error."
          size="md"
        />
        <Metric
          label="Denoising"
          value={denoisingEvents}
          tooltip="SSM state resets to cure hallucinations."
          size="md"
        />
        <Metric
          label="Dreams"
          value={dreamsGenerated}
          tooltip="Synthetic variations generated for generalization."
          size="md"
        />
      </div>
    </Panel>
  );
}
