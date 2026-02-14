import { Panel } from '../ui/Panel';
import { Metric } from '../ui/Metric';
import { ProgressBar } from '../ui/ProgressBar';
import type { HomeostasisStatus } from '../../types';
import { Battery, Zap } from 'lucide-react';

interface MetabolismPanelProps {
  homeostasis: HomeostasisStatus;
}

export function MetabolismPanel({ homeostasis }: MetabolismPanelProps) {
  // Safe defaults
  const glucose = homeostasis?.glucose ?? 1.0;
  const metabolicLoad = homeostasis?.metabolic_load ?? 0;
  const status = homeostasis?.status ?? 'NORMAL';

  const getBadge = () => {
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
  const glucoseColor = glucosePercent < 30 
    ? 'var(--red)' 
    : glucosePercent > 80 
      ? 'var(--green)' 
      : 'var(--cyan)';

  return (
    <Panel title="Metabolism (Virtual Glucose)" badge={getBadge()}>
      <div className="space-y-3">
        <div className="space-y-1">
          <div className="flex justify-between items-center">
            <Metric
              label="Glucose (G_t)"
              value={`${glucosePercent.toFixed(1)}%`}
              tooltip="Virtual energy derived from battery, thermal headroom, and CPU idle. Gates System 2 usage."
              size="md"
            />
            <Battery className="w-4 h-4 text-[var(--text-muted)]" />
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
            tooltip="Accumulated fatigue from cognitive work. Increases with token generation and perplexity."
            size="sm"
          />
          <Zap className="w-4 h-4 text-[var(--text-muted)]" />
        </div>
      </div>
    </Panel>
  );
}
