import { Panel } from '../ui/Panel';
import type { SystemStatus } from '../../types';
import { Cpu, Zap, Brain, GitBranch } from 'lucide-react';

interface ModelInfoPanelProps {
  status: SystemStatus;
}

export function ModelInfoPanel({ status }: ModelInfoPanelProps) {
  const { plasticity, dual_process, sensation, ego } = status;
  
  // Calculate effective model state with safe defaults
  const hasAdapter = (plasticity?.ttt?.total_updates || 0) > 0 || (plasticity?.shadow?.triad_updates || 0) > 0;
  const isLearning = plasticity?.ttt?.enabled ?? true;
  
  // Safe access to nested values
  const entropyThreshold = dual_process?.entropy_monitor?.threshold ?? 2.0;
  const baseLr = sensation?.kalman_damper?.base_lr ?? 0.001;
  const klMaxDivergence = ego?.kl_max_divergence ?? 1.0;

  return (
    <Panel 
      title="Model Architecture"
      badge={{
        text: hasAdapter ? 'ADAPTED' : 'BASE',
        variant: hasAdapter ? 'success' : 'info'
      }}
    >
      <div className="space-y-3">
        {/* Architecture Overview */}
        <div className="bg-[var(--surface-highlight)] rounded-lg p-3 border border-[var(--border)]">
          <div className="flex items-center gap-2 mb-2">
            <Brain className="w-4 h-4 text-[var(--purple)]" />
            <span className="text-[11px] font-semibold text-[var(--text)]">Living Model Architecture</span>
          </div>
          <div className="grid grid-cols-2 gap-2 text-[10px]">
            <div className="flex items-center gap-1.5">
              <div className="w-2 h-2 rounded-full bg-[var(--info)]" />
              <span className="text-[var(--text-dim)]">System 1: Neural Engine (Fast)</span>
            </div>
            <div className="flex items-center gap-1.5">
              <div className="w-2 h-2 rounded-full bg-[var(--purple)]" />
              <span className="text-[var(--text-dim)]">System 2: GPU/AMX (Reflective)</span>
            </div>
          </div>
        </div>

        {/* Components */}
        <div className="grid grid-cols-2 gap-3">
          <div className="flex items-center gap-2">
            <Cpu className="w-3.5 h-3.5 text-[var(--info)]" />
            <div>
              <div className="text-[9px] uppercase tracking-[1px] text-[var(--text-muted)]">Backbone</div>
              <div className="text-[11px] font-semibold text-[var(--text)]">Frozen Weights</div>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <GitBranch className="w-3.5 h-3.5 text-[var(--orange)]" />
            <div>
              <div className="text-[9px] uppercase tracking-[1px] text-[var(--text-muted)]">Adapter</div>
              <div className="text-[11px] font-semibold text-[var(--text)]">
                rsLoRA (r={8})
              </div>
            </div>
          </div>
        </div>

        {/* Learning Status */}
        <div className="pt-2 border-t border-[var(--border)]">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Zap className={`w-3.5 h-3.5 ${isLearning ? 'text-[var(--warning)]' : 'text-[var(--text-muted)]'}`} />
              <span className="text-[10px] text-[var(--text-dim)]">Test-Time Training</span>
            </div>
            <span className={`text-[10px] font-semibold ${isLearning ? 'text-[var(--success)]' : 'text-[var(--text-muted)]'}`}>
              {isLearning ? 'ACTIVE' : 'DISABLED'}
            </span>
          </div>
        </div>

        {/* Key Metrics */}
        <div className="grid grid-cols-3 gap-2 pt-2 border-t border-[var(--border)]">
          <div className="text-center">
            <div className="text-[16px] font-bold text-[var(--accent)]">
              {entropyThreshold.toFixed(1)}
            </div>
            <div className="text-[8px] uppercase tracking-[0.5px] text-[var(--text-muted)]">Entropy Thresh</div>
          </div>
          <div className="text-center">
            <div className="text-[16px] font-bold text-[var(--purple)]">
              {baseLr.toExponential(0)}
            </div>
            <div className="text-[8px] uppercase tracking-[0.5px] text-[var(--text-muted)]">TTT LR</div>
          </div>
          <div className="text-center">
            <div className="text-[16px] font-bold text-[var(--success)]">
              {klMaxDivergence.toFixed(1)}
            </div>
            <div className="text-[8px] uppercase tracking-[0.5px] text-[var(--text-muted)]">KL Max</div>
          </div>
        </div>
      </div>
    </Panel>
  );
}
