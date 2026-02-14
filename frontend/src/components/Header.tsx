import { Activity, Clock, Coins, Database, Zap } from 'lucide-react';
import type { SystemStatus, EndocrineStatus, ProprioceptionStatus } from '../types';
import { clsx } from 'clsx';

interface HeaderProps {
  connected: boolean;
  status: SystemStatus | null;
}

function formatUptime(seconds: number): string {
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = Math.floor(seconds % 60);
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}

function getMoodString(endo: EndocrineStatus): string {
  const moods: string[] = [];
  if (endo.dopamine > 0.6) moods.push('Curious');
  else if (endo.dopamine > 0.3) moods.push('Interested');
  
  if (endo.cortisol > 0.6) moods.push('Stressed');
  else if (endo.cortisol > 0.3) moods.push('Alert');
  
  if (endo.serotonin > 0.65) moods.push('Content');
  else if (endo.serotonin < 0.35) moods.push('Guarded');
  
  return moods.length > 0 ? moods.join(' & ') : 'Baseline';
}

function getMoodColor(endo: EndocrineStatus): string {
  if (endo.cortisol > 0.4) return 'bg-red-500/10 text-red-400 border-red-500/20';
  if (endo.dopamine > 0.3) return 'bg-cyan-500/10 text-cyan-400 border-cyan-500/20';
  if (endo.serotonin > 0.6) return 'bg-purple-500/10 text-purple-400 border-purple-500/20';
  return 'bg-[var(--surface-highlight)] text-[var(--text-muted)] border-[var(--border)]';
}

function getProprioceptionStatus(proprio: ProprioceptionStatus | undefined): { text: string, color: string } | null {
  if (!proprio) return null;
  
  if (proprio.ssm_saturation_feeling === 'overwhelmed') {
    return { text: 'OVERWHELMED', color: 'text-red-400 animate-pulse' };
  }
  if (proprio.transformer_latency_feeling === 'groggy') {
    return { text: 'GROGGY', color: 'text-orange-400' };
  }
  return { text: 'NORMAL', color: 'text-[var(--text-muted)]' };
}

export function Header({ connected, status }: HeaderProps) {
  const uptime = status?.state.uptime_seconds || 0;
  const tokenCount = status?.homeostasis.token_count || 0;
  const episodes = status?.memory.episodes || 0;
  const endocrine = status?.endocrine;
  const proprio = status?.ssm?.proprioception;
  
  const somaticState = getProprioceptionStatus(proprio);

  return (
    <header className="flex items-center justify-between px-6 py-4 bg-[var(--bg)] border-b border-[var(--border)] z-20">
      <div className="flex items-center gap-6">
        <div className="flex items-center gap-3">
          <div className="relative flex h-3 w-3">
            {connected && <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-green-400 opacity-75"></span>}
            <span className={clsx(
              "relative inline-flex rounded-full h-3 w-3",
              connected ? "bg-green-500" : "bg-red-500"
            )}></span>
          </div>
          
          <h1 className="text-sm font-bold tracking-widest text-[var(--text)] uppercase flex items-center gap-2">
            <Zap className="w-4 h-4 text-[var(--accent)]" />
            Neuro Mark IV
          </h1>
        </div>

        {endocrine && (
          <div className={clsx(
            'text-[10px] font-medium px-3 py-1 rounded-full border transition-all duration-500 uppercase tracking-wide',
            getMoodColor(endocrine)
          )}>
            {getMoodString(endocrine)}
          </div>
        )}
        
        {somaticState && somaticState.text !== 'NORMAL' && (
          <div className={clsx(
            'text-[10px] font-bold px-2 py-0.5 rounded border border-red-500/30 bg-red-500/5 uppercase tracking-wide',
            somaticState.color
          )}>
            {somaticState.text}
          </div>
        )}
      </div>

      <div className="flex items-center gap-6 text-xs text-[var(--text-muted)]">
        <div className="flex items-center gap-2" title="Time since the system was started">
          <Clock className="w-3.5 h-3.5" />
          <span className="font-mono text-[var(--text)]">{formatUptime(uptime)}</span>
        </div>
        
        <div className="w-px h-4 bg-[var(--border)]" />
        
        <div className="flex items-center gap-2" title="Total tokens processed and generated">
          <Coins className="w-3.5 h-3.5" />
          <span className="font-mono text-[var(--text)]">{tokenCount.toLocaleString()}</span>
          <span className="text-[10px] uppercase">tok</span>
        </div>
        
        <div className="w-px h-4 bg-[var(--border)]" />
        
        <div className="flex items-center gap-2" title="Total number of interaction episodes stored in memory">
          <Database className="w-3.5 h-3.5" />
          <span className="font-mono text-[var(--text)]">{episodes}</span>
          <span className="text-[10px] uppercase">eps</span>
        </div>
        
        <div className="w-px h-4 bg-[var(--border)]" />
        
        <div className="flex items-center gap-2 min-w-[100px] justify-end" title="System activity status">
          <Activity className={clsx(
            'w-3.5 h-3.5',
            status?.state.generating_response ? 'text-[var(--accent)] animate-pulse' : ''
          )} />
          <span className={clsx(
            'font-semibold uppercase tracking-wide',
            status?.state.generating_response ? 'text-[var(--accent)]' : 'text-[var(--text-muted)]'
          )}>
            {status?.state.generating_response ? 'Thinking' : 'Standby'}
          </span>
        </div>
      </div>
    </header>
  );
}
