import { clsx } from 'clsx';
import { Tooltip } from './Tooltip';

interface TelemetryChipProps {
  text: string;
  variant?: 'default' | 'highlight' | 'warning' | 'danger' | 'dopamine' | 'norepinephrine' | 'serotonin' | 'valence-pos' | 'valence-neg';
  tooltip?: string;
}

const variantStyles = {
  default: 'bg-[var(--surface-highlight)] text-[var(--text-muted)] border-[var(--border)]',
  highlight: 'bg-blue-500/10 text-blue-400 border-blue-500/20',
  warning: 'bg-yellow-500/10 text-yellow-400 border-yellow-500/20',
  danger: 'bg-red-500/10 text-red-400 border-red-500/20',
  dopamine: 'bg-cyan-500/10 text-cyan-400 border-cyan-500/20',
  norepinephrine: 'bg-orange-500/10 text-orange-400 border-orange-500/20',
  serotonin: 'bg-green-500/10 text-green-400 border-green-500/20',
  'valence-pos': 'bg-green-500/10 text-green-400 border-green-500/20',
  'valence-neg': 'bg-red-500/10 text-red-400 border-red-500/20',
};

export function TelemetryChip({ text, variant = 'default', tooltip }: TelemetryChipProps) {
  const chip = (
    <span className={clsx(
      'text-[10px] font-mono px-2 py-0.5 rounded border whitespace-nowrap transition-colors',
      variantStyles[variant]
    )}>
      {text}
    </span>
  );

  if (tooltip) {
    return (
      <Tooltip content={tooltip} delayDuration={100}>
        <span className="cursor-help">{chip}</span>
      </Tooltip>
    );
  }

  return chip;
}
