import { clsx } from 'clsx';
import type { ReactNode } from 'react';

interface PanelProps {
  title: string;
  badge?: {
    text: string;
    variant: 'success' | 'warning' | 'danger' | 'info' | 'purple' | 'cyan';
  };
  children: ReactNode;
  className?: string;
  active?: boolean;
}

const badgeVariants = {
  success: 'bg-green-500/10 text-green-400 border-green-500/20',
  warning: 'bg-yellow-500/10 text-yellow-400 border-yellow-500/20',
  danger: 'bg-red-500/10 text-red-400 border-red-500/20',
  info: 'bg-blue-500/10 text-blue-400 border-blue-500/20',
  purple: 'bg-purple-500/10 text-purple-400 border-purple-500/20',
  cyan: 'bg-cyan-500/10 text-cyan-400 border-cyan-500/20',
};

export function Panel({ 
  title, 
  badge, 
  children, 
  className,
  active = false 
}: PanelProps) {
  return (
    <div 
      className={clsx(
        'glass-panel rounded-xl overflow-hidden transition-all duration-300 flex-shrink-0',
        active && 'ring-1 ring-blue-500/50 shadow-[0_0_20px_rgba(59,130,246,0.1)]',
        className
      )}
    >
      <div className="flex items-center justify-between px-4 py-3 border-b border-white/5 bg-white/[0.02]">
        <span className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)]">
          {title}
        </span>
        {badge && (
          <span className={clsx(
            'text-[10px] px-2 py-0.5 rounded-full font-medium border',
            badgeVariants[badge.variant]
          )}>
            {badge.text}
          </span>
        )}
      </div>
      <div className="p-4">
        {children}
      </div>
    </div>
  );
}
