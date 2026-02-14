import { ArrowUp, ArrowDown, Minus } from 'lucide-react';
import { Tooltip } from './Tooltip';

interface ModulatedParamProps {
  label: string;
  value: number;
  baseValue: number;
  format?: (v: number) => string;
  tooltip?: string;
  invertDirection?: boolean;
}

export function ModulatedParam({
  label,
  value,
  baseValue,
  format = (v) => v.toFixed(2),
  tooltip,
  invertDirection = false,
}: ModulatedParamProps) {
  const diff = value - baseValue;
  const threshold = baseValue * 0.02; // 2% threshold for neutral

  const getArrow = () => {
    if (Math.abs(diff) < threshold) {
      return <Minus className="w-3 h-3 text-[var(--text-muted)]" />;
    }
    const isUp = invertDirection ? diff < 0 : diff > 0;
    if (isUp) {
      return <ArrowUp className="w-3 h-3 text-[var(--success)]" />;
    }
    return <ArrowDown className="w-3 h-3 text-[var(--danger)]" />;
  };

  const content = (
    <div className="flex flex-col gap-1 bg-[var(--surface-highlight)] p-2 rounded-lg border border-[var(--border)]">
      <span className="text-[9px] uppercase tracking-wider font-semibold text-[var(--text-muted)]">
        {label}
      </span>
      <span className="text-sm font-mono font-bold text-[var(--text)] flex items-center justify-between">
        {format(value)}
        {getArrow()}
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
