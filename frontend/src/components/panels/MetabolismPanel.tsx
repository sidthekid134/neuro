import { Panel } from '../ui/Panel';
import { Metric } from '../ui/Metric';
import { ProgressBar } from '../ui/ProgressBar';
import type { HomeostasisStatus } from '../../types';
import { Battery, Zap, Cloud } from 'lucide-react';

interface MetabolismPanelProps {
  homeostasis: HomeostasisStatus;
}

export function MetabolismPanel({ homeostasis }: MetabolismPanelProps) {
  // Safe defaults
  const glucose = homeostasis?.glucose ?? 1.0;
  const metabolicLoad = homeostasis?.metabolic_load ?? 0;
  const status = homeostasis?.status ?? 'NORMAL';
  const daydreaming = homeostasis?.daydreaming ?? false;

  const getBadge = () => {
    if (daydreaming) {
      return { text: 'DAYDREAMING', variant: 'purple' as const };
    }
    switch (status) {
      case 'CRITICAL':
        return { text: 'STARVATION', variant: 'danger' as const };
      case 'TIRED':
        return { text: 'FATIGUED', variant: 'warning' as const };
      case 'ABUNDANCE':
        return { text: 'ABUNDANCE', variant: 'success' as const };
      default:
        return { text: 'NORMAL', variant: 'cyan' as const };
    }
  };

  const glucosePercent = glucose * 100;
  const glucoseColor = glucosePercent < 20 
    ? 'var(--red)' 
    : glucosePercent > 80 
      ? 'var(--purple)' 
      : 'var(--cyan)';

  return (
    <Panel title="Metabolism (Virtual Glucose)" badge={getBadge()}>
      <div className="space-y-3">
        <div className="space-y-1">
          <div className="flex justify-between items-center">
            <Metric
              label="Glucose (G_t)"
              value={`${glucosePercent.toFixed(1)}%`}
              tooltip="G_t = Battery * Thermal_Headroom. Gates System 2 usage."
              size="md"
            />
            {daydreaming ? (
              <Cloud className="w-4 h-4 text-[var(--accent)] animate-pulse" />
            ) : (
              <Battery className="w-4 h-4 text-[var(--text-muted)]" />
            )}
          </div>
          <ProgressBar
            value={glucosePercent}
            max={100}
            color={glucoseColor}
            height="md"
            glow={glucosePercent > 80}
          />
        </div>
        
        <div className="flex justify-between items-center pt-2 border-t border-[var(--border)]">
          <Metric
            label="Metabolic Load (L_t)"
            value={metabolicLoad.toFixed(2)}
            tooltip="Accumulated fatigue. SSM=1 unit, Transformer=10+N² units."
            size="sm"
          />
          <Zap className="w-4 h-4 text-[var(--text-muted)]" />
        </div>
      </div>
    </Panel>
  );
}
