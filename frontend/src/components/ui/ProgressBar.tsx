import { clsx } from 'clsx';
import { useMemo } from 'react';

interface ProgressBarProps {
  value: number;
  max?: number;
  color?: string;
  colorStops?: { threshold: number; color: string }[];
  className?: string;
  glow?: boolean;
  height?: 'sm' | 'md' | 'lg';
  showValue?: boolean;
}

export function ProgressBar({
  value,
  max = 100,
  color,
  colorStops,
  className,
  glow = false,
  height = 'sm',
  showValue = false,
}: ProgressBarProps) {
  const percentage = Math.min(100, Math.max(0, (value / max) * 100));

  const computedColor = useMemo(() => {
    if (color) return color;
    if (!colorStops) return 'var(--accent)';
    
    // Find the appropriate color based on percentage
    // Sort stops by threshold descending to find the highest matching threshold
    const sorted = [...colorStops].sort((a, b) => b.threshold - a.threshold);
    
    for (const stop of sorted) {
      if (percentage >= stop.threshold) {
        return stop.color;
      }
    }
    
    // Fallback to the lowest threshold color or accent
    return sorted[sorted.length - 1]?.color || 'var(--accent)';
  }, [color, colorStops, percentage]);

  const heightClasses = {
    sm: 'h-1.5',
    md: 'h-2',
    lg: 'h-3',
  };

  return (
    <div className={clsx("flex items-center gap-3 w-full", className)}>
      <div className={clsx(
        'flex-1 bg-[var(--surface-highlight)] rounded-full overflow-hidden border border-[var(--border)]',
        heightClasses[height]
      )}>
        <div
          className={clsx(
            'h-full rounded-full transition-all duration-500 ease-out',
            glow && 'shadow-[0_0_10px_var(--glow-color)]'
          )}
          style={{
            width: `${percentage}%`,
            background: computedColor,
            '--glow-color': computedColor,
          } as React.CSSProperties}
        />
      </div>
      {showValue && (
        <span className="text-xs font-mono font-medium text-[var(--text-muted)] min-w-[3ch] text-right">
          {Math.round(percentage)}%
        </span>
      )}
    </div>
  );
}
