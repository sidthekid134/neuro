import { Panel } from '../ui/Panel';
import { Metric } from '../ui/Metric';
import { ProgressBar } from '../ui/ProgressBar';
import type { MemoryStatus, HomeostasisStatus } from '../../types';
import { Database, MessageSquare, Layers } from 'lucide-react';

interface ContextInfoPanelProps {
  memory: MemoryStatus;
  homeostasis: HomeostasisStatus;
  messageCount: number;
  totalTokens: number;
}

export function ContextInfoPanel({ 
  memory, 
  homeostasis, 
  messageCount,
  totalTokens 
}: ContextInfoPanelProps) {
  // Safe defaults
  const tokenCount = homeostasis?.token_count ?? 0;
  const episodes = memory?.episodes ?? 0;
  
  // Estimate context usage based on token count
  // Assuming a ~4096 or 8192 context window for typical models
  const maxContext = 8192;
  const contextUsage = Math.min(100, (tokenCount / maxContext) * 100);

  return (
    <Panel title="Context & Memory">
      <div className="grid grid-cols-2 gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-1.5 mb-1">
            <Layers className="w-3 h-3 text-blue-400" />
            <Metric
              label="Context Usage"
              value={`${contextUsage.toFixed(0)}%`}
              tooltip="Estimated context window utilization. When this approaches 100%, older context may be truncated."
              size="sm"
            />
          </div>
          <ProgressBar
            value={contextUsage}
            max={100}
            colorStops={[
              { threshold: 0, color: 'var(--green)' },
              { threshold: 50, color: 'var(--yellow)' },
              { threshold: 80, color: 'var(--red)' },
            ]}
            height="sm"
          />
        </div>
        
        <div className="flex items-center gap-1.5">
          <Database className="w-3 h-3 text-purple-400" />
          <Metric
            label="Episodic Memory"
            value={episodes}
            tooltip="Total number of interaction episodes stored in the Hippocampal memory system. These provide long-term context via retrieval."
            size="sm"
          />
        </div>
      </div>

      <div className="mt-3 pt-3 border-t border-[var(--border)]">
        <div className="grid grid-cols-3 gap-2">
          <div className="flex items-center gap-1.5">
            <MessageSquare className="w-3 h-3 text-cyan-400" />
            <div className="text-[10px]">
              <span className="text-cyan-400 font-semibold">{messageCount}</span>
              <span className="text-[var(--text-muted)] ml-1">messages</span>
            </div>
          </div>
          <div className="text-[10px]">
            <span className="text-blue-400 font-semibold">{totalTokens.toLocaleString()}</span>
            <span className="text-[var(--text-muted)] ml-1">tokens gen</span>
          </div>
          <div className="text-[10px]">
            <span className="text-purple-400 font-semibold">{tokenCount.toLocaleString()}</span>
            <span className="text-[var(--text-muted)] ml-1">total tok</span>
          </div>
        </div>
      </div>
    </Panel>
  );
}
