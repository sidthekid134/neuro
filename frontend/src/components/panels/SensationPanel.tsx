import { Panel } from '../ui/Panel';
import { Metric } from '../ui/Metric';
import { ProgressBar } from '../ui/ProgressBar';
import type { SensationStatus, InteractionMetadata } from '../../types';

interface SensationPanelProps {
  sensation: SensationStatus;
  lastInteraction: InteractionMetadata | null;
}

export function SensationPanel({ sensation, lastInteraction }: SensationPanelProps) {
  // Safe defaults
  const kalman = sensation?.kalman_damper;
  const discovery = sensation?.discovery;
  
  const discoveryMode = lastInteraction?.discovery?.mode || 'none';
  
  const getDiscoveryBadge = () => {
    switch (discoveryMode) {
      case 'internal':
        return { text: 'INTERNAL', variant: 'cyan' as const };
      case 'social':
        return { text: 'SOCIAL', variant: 'purple' as const };
      case 'external':
        return { text: 'EXTERNAL', variant: 'warning' as const };
      default:
        return { text: 'NONE', variant: 'info' as const };
    }
  };

  const kalmanGain = lastInteraction?.kalman?.gain ?? 0;
  const kalmanConf = lastInteraction?.kalman?.confidence ?? kalman?.current_confidence ?? 0;
  const deficitType = lastInteraction?.gradient_topology?.deficit_type ?? 'none';
  const gradNorm = lastInteraction?.gradient_topology?.total_norm ?? 0;
  const salience = lastInteraction?.salience ?? 0;
  const memorability = lastInteraction?.memorability ?? 0;
  
  const learnCount = kalman?.learn_count ?? 0;
  const rejectCount = kalman?.reject_count ?? 0;
  const totalDiscoveries = discovery?.total_discoveries ?? 0;
  const internalDisc = discovery?.internal ?? 0;
  const socialDisc = discovery?.social ?? 0;
  const externalDisc = discovery?.external ?? 0;

  return (
    <Panel title="Sensation & Discovery" badge={getDiscoveryBadge()}>
      <div className="grid grid-cols-2 gap-3">
        <Metric
          label="Kalman Gain"
          value={kalmanGain.toFixed(2)}
          tooltip="Learning Rate Modulator (K). High Error + Low Confidence = High Gain (Learning). High Error + High Confidence = Low Gain (treat as Noise). The 'permeability' of the learning gate."
          size="md"
        />
        <Metric
          label="Confidence"
          value={kalmanConf.toFixed(2)}
          tooltip="Internal Confidence (inverse variance). How sure the model is about its own predictions. Low confidence + high error = learning opportunity."
          size="md"
        />
        <Metric
          label="Deficit Type"
          value={deficitType}
          tooltip="Source of error from gradient topology. 'Factual' (MLP spike) = Unknown entity. 'Contextual' (Attention spike) = Lost thread of logic."
          size="sm"
        />
        <Metric
          label="Grad Norm"
          value={gradNorm.toFixed(2)}
          tooltip="Gradient Magnitude. The 'Pain' of error. High norm = high surprise/learning signal. Used to detect trauma spikes and drive plasticity."
          size="sm"
        />
      </div>

      <div className="mt-3 grid grid-cols-3 gap-2">
        <Metric
          label="Learn / Reject"
          value={`${learnCount} / ${rejectCount}`}
          tooltip="Count of TTT updates accepted vs rejected by the Kalman Damper. Shows how often the system chooses to learn vs ignore."
          size="sm"
        />
        <Metric
          label="Discoveries"
          value={totalDiscoveries}
          tooltip="Total number of epistemic discovery loops triggered. Active inquiry when internal reasoning isn't sufficient."
          size="sm"
        />
        <Metric
          label="Int / Soc / Ext"
          value={`${internalDisc} / ${socialDisc} / ${externalDisc}`}
          tooltip="Breakdown of discovery types: Internal (Chain of Thought), Social (Question to user), External (Search query)."
          size="sm"
        />
      </div>

      <div className="mt-3 pt-3 border-t border-[var(--border)] grid grid-cols-2 gap-3">
        <div className="space-y-1">
          <Metric
            label="Salience"
            value={salience.toFixed(2)}
            tooltip="Interaction Intensity (0-1). How important/intense this interaction is. From the Fast Amygdala head. Determines immediate attention."
            size="sm"
          />
          <ProgressBar
            value={salience * 100}
            max={100}
            color="var(--pink)"
            height="sm"
            glow={salience > 0.5}
          />
        </div>
        <div className="space-y-1">
          <Metric
            label="Memorability"
            value={memorability.toFixed(2)}
            tooltip="Long-term storage score. Weighted sum of Novelty (S), Salience (A), Gradient Pain (G), and Kalman Confidence (K). Formula: S×1.0 + A×5.0 + G×1.5 + (1-K)×2.0"
            size="sm"
          />
          <ProgressBar
            value={memorability}
            max={6}
            color="var(--purple)"
            height="sm"
            glow={memorability > 4}
          />
        </div>
      </div>
    </Panel>
  );
}
