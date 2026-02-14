import { Tooltip } from './Tooltip';

interface ValenceGaugeProps {
  value: number; // -1 to +1
  tooltip?: string;
}

export function ValenceGauge({ value, tooltip }: ValenceGaugeProps) {
  // Convert -1..+1 to 0..100%
  const position = ((value + 1) / 2) * 100;
  
  const getMarkerColor = () => {
    if (value > 0.2) return 'bg-[var(--success)] shadow-[0_0_8px_var(--success)]';
    if (value < -0.2) return 'bg-[var(--danger)] shadow-[0_0_8px_var(--danger)]';
    return 'bg-[var(--text-muted)]';
  };

  const content = (
    <div className="relative w-full h-8 bg-[var(--surface-highlight)] rounded-lg overflow-hidden mt-2 border border-[var(--border)]">
      {/* Labels */}
      <span className="absolute left-2 top-1/2 -translate-y-1/2 text-[9px] font-bold uppercase text-[var(--text-muted)] tracking-wider">
        -1 Aversive
      </span>
      <span className="absolute right-2 top-1/2 -translate-y-1/2 text-[9px] font-bold uppercase text-[var(--text-muted)] tracking-wider">
        +1 Reward
      </span>
      
      {/* Center line */}
      <div className="absolute left-1/2 top-1 bottom-1 w-px bg-[var(--border-highlight)] z-[1]" />
      
      {/* Marker */}
      <div
        className={`absolute top-1 bottom-1 w-1.5 rounded-full transition-all duration-500 z-[2] ${getMarkerColor()}`}
        style={{ left: `calc(${position}% - 3px)` }}
      />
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
