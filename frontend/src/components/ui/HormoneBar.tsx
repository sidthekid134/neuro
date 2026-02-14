import { clsx } from 'clsx';
import { Tooltip } from './Tooltip';

interface HormoneBarProps {
  label: string;
  value: number;
  color: 'dopamine' | 'norepinephrine' | 'serotonin' | 'cortisol' | 'oxytocin';
  tooltip?: string;
}

const colorStyles = {
  dopamine: {
    gradient: 'linear-gradient(90deg, var(--info), var(--accent))',
    labelColor: 'text-[var(--info)]',
    valueColor: 'text-[var(--info)]',
    glowColor: 'rgba(6,182,212,0.3)',
  },
  norepinephrine: {
    gradient: 'linear-gradient(90deg, var(--warning), var(--danger))',
    labelColor: 'text-[var(--warning)]',
    valueColor: 'text-[var(--warning)]',
    glowColor: 'rgba(239,68,68,0.3)',
  },
  serotonin: {
    gradient: 'linear-gradient(90deg, var(--success), var(--info))',
    labelColor: 'text-[var(--success)]',
    valueColor: 'text-[var(--success)]',
    glowColor: 'rgba(34,197,94,0.3)',
  },
  cortisol: {
    gradient: 'linear-gradient(90deg, #f97316, #ef4444)', // Orange to Red
    labelColor: 'text-orange-500',
    valueColor: 'text-orange-500',
    glowColor: 'rgba(249,115,22,0.3)',
  },
  oxytocin: {
    gradient: 'linear-gradient(90deg, #d946ef, #a855f7)', // Pink to Purple
    labelColor: 'text-fuchsia-500',
    valueColor: 'text-fuchsia-500',
    glowColor: 'rgba(217,70,239,0.3)',
  },
};

export function HormoneBar({ label, value, color, tooltip }: HormoneBarProps) {
  const styles = colorStyles[color];
  const percentage = Math.min(100, value * 100);
  const isHigh = value > 0.3;

  const content = (
    <div className="flex items-center gap-3 py-2">
      <span className={clsx(
        'text-[10px] font-bold uppercase tracking-wider w-24 flex-shrink-0',
        styles.labelColor
      )}>
        {label}
      </span>
      <div className="flex-1 h-2 bg-[var(--surface-highlight)] rounded-full overflow-hidden relative border border-[var(--border)]">
        <div
          className="h-full rounded-full transition-all duration-500"
          style={{
            width: `${percentage}%`,
            background: styles.gradient,
            boxShadow: isHigh ? `0 0 12px ${styles.glowColor}` : 'none',
          }}
        />
      </div>
      <span className={clsx(
        'text-xs font-mono font-bold w-12 text-right flex-shrink-0',
        styles.valueColor
      )}>
        {value.toFixed(2)}
      </span>
    </div>
  );

  if (tooltip) {
    return (
      <Tooltip content={tooltip}>
        <div className="cursor-help transition-opacity hover:opacity-80">{content}</div>
      </Tooltip>
    );
  }

  return content;
}
