import { Panel } from '../ui/Panel';
import { Metric } from '../ui/Metric';
import { ProgressBar } from '../ui/ProgressBar';
import type { HomeostasisStatus } from '../../types';
import { Brain, Zap, Cloud } from 'lucide-react';

interface HomeostasisPanelProps {
  homeostasis: HomeostasisStatus;
  state?: any; // Kept for interface compatibility but unused
}

export function HomeostasisPanel({ homeostasis }: HomeostasisPanelProps) {
  // Safe defaults
  const metabolicLoad = homeostasis?.metabolic_load ?? 0;
  const glucose = homeostasis?.glucose ?? 1.0;
  const recentPerplexity = homeostasis?.recent_perplexity ?? 0;
  const tokenCount = homeostasis?.token_count ?? 0;
  const daydreaming = homeostasis?.daydreaming ?? false;

  const getBadge = () => {
    if (daydreaming) {
      return { text: 'DAYDREAMING', variant: 'purple' as const };
    }
    switch (homeostasis?.status) {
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
    <Panel title="Homeostasis" badge={getBadge()}>
      <div className="grid grid-cols-2 gap-3">
        <div className="space-y-1">
          <div className="flex justify-between items-center">
            <Metric
              label="Glucose (G_t)"
              value={`${glucosePercent.toFixed(1)}%`}
              tooltip="G_t = Battery * Thermal_Headroom. Gates System 2 usage."
              size="md"
            />
            {daydreaming && <Cloud className="w-3 h-3 text-[var(--accent)] animate-pulse" />}
          </div>
          <ProgressBar
            value={glucosePercent}
            max={100}
            color={glucoseColor}
            height="md"
            glow={glucosePercent > 80}
          />
        </div>
        
        <Metric
          label="Perplexity"
          value={recentPerplexity.toFixed(2)}
          tooltip="Queasiness (E) signal. Measures mismatch between internal world model and external reality."
          size="md"
        />
      </div>
      
      <div className="mt-3 pt-3 border-t border-[var(--border)]">
        <div className="grid grid-cols-2 gap-2">
          <div className="flex items-center gap-1.5 text-[10px] text-[var(--text-muted)]">
            <Zap className="w-3 h-3" />
            <span>Load: {metabolicLoad.toFixed(1)}</span>
          </div>
          <div className="flex items-center gap-1.5 text-[10px] text-[var(--text-muted)]">
            <Brain className="w-3 h-3" />
            <span>Tokens: {tokenCount}</span>
          </div>
        </div>
      </div>
    </Panel>
  );
}
