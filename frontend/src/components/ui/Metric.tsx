import { clsx } from 'clsx';
import { Tooltip } from './Tooltip';

interface MetricProps {
  label: string;
  value: string | number;
  tooltip?: string;
  size?: 'sm' | 'md' | 'lg';
  className?: string;
}

export function Metric({ 
  label, 
  value, 
  tooltip, 
  size = 'md',
  className 
}: MetricProps) {
  const valueSize = {
    sm: 'text-sm',
    md: 'text-lg',
    lg: 'text-2xl',
  };

  const content = (
    <div className={clsx('flex flex-col gap-1', className)}>
      <span className="text-[10px] uppercase tracking-wider font-semibold text-[var(--text-muted)]">
        {label}
      </span>
      <span className={clsx('font-mono font-bold text-[var(--text)] leading-none', valueSize[size])}>
        {value}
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
