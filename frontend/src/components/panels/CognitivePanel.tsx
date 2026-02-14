import { Panel } from '../ui/Panel';
import { Metric } from '../ui/Metric';
import { ProgressBar } from '../ui/ProgressBar';
import type { UserModelStatus, ChronoStatus } from '../../types';
import { User, Clock } from 'lucide-react';

interface CognitivePanelProps {
  userModel: UserModelStatus;
  chrono: ChronoStatus;
}

export function CognitivePanel({ userModel, chrono }: CognitivePanelProps) {
  // Safe defaults
  const currentState = userModel?.current_state || 'Neutral';
  const goalState = userModel?.goal_state || 'Unknown';
  const tau = userModel?.tau || 1.0;
  
  const timeRate = chrono?.subjective_time_rate || 1.0;
  const horizon = chrono?.prediction_horizon || 10;
  const entropyClock = chrono?.entropy_clock || 0;

  return (
    <Panel title="Cognitive State (Mark III)">
      <div className="space-y-4">
        {/* User Model Section */}
        <div className="space-y-2">
          <div className="flex items-center gap-2 text-xs font-medium text-[var(--text-muted)] uppercase tracking-wider">
            <User className="w-3 h-3" />
            <span>User Model (Theory of Mind)</span>
          </div>
          
          <div className="grid grid-cols-2 gap-3 bg-[var(--bg-subtle)] p-2 rounded-md border border-[var(--border)]">
            <div>
              <div className="text-[10px] text-[var(--text-muted)] mb-0.5">Current State</div>
              <div className="text-xs font-semibold text-blue-400 truncate" title={currentState}>
                {currentState}
              </div>
            </div>
            <div>
              <div className="text-[10px] text-[var(--text-muted)] mb-0.5">Goal State</div>
              <div className="text-xs font-semibold text-purple-400 truncate" title={goalState}>
                {goalState}
              </div>
            </div>
          </div>

          <div className="flex items-center justify-between mt-2">
            <Metric
              label="Narrative Relevance (τ)"
              value={tau.toFixed(2)}
              tooltip="Dynamic Gating Threshold. Controls how much information is allowed into memory based on fatigue, curiosity, and trust."
              size="sm"
            />
            <div className="w-24">
               <ProgressBar 
                 value={Math.min(100, tau * 50)} // Scale 0-2 to 0-100 roughly
                 max={100}
                 color="var(--cyan)"
                 height="sm"
               />
            </div>
          </div>
        </div>

        {/* Chrono Section */}
        <div className="pt-3 border-t border-[var(--border)] space-y-2">
          <div className="flex items-center gap-2 text-xs font-medium text-[var(--text-muted)] uppercase tracking-wider">
            <Clock className="w-3 h-3" />
            <span>Chrono-Architecture</span>
          </div>

          <div className="grid grid-cols-3 gap-2">
            <Metric
              label="Subj. Time Rate"
              value={`${timeRate.toFixed(2)}x`}
              tooltip="Subjective perception of time based on entropy density. >1.0 means time feels slower (high novelty)."
              size="sm"
              className="text-yellow-400"
            />
            <Metric
              label="Pred. Horizon (Ht)"
              value={horizon}
              tooltip="Temporal depth of simulation. Shrinks under stress (reactive), expands when calm (strategic)."
              size="sm"
              className="text-green-400"
            />
            <Metric
              label="Entropy Clock"
              value={entropyClock.toFixed(1)}
              tooltip="Internal clock ticks based on accumulated novelty."
              size="sm"
              className="text-[var(--text-muted)]"
            />
          </div>
        </div>
      </div>
    </Panel>
  );
}
