import { Panel } from '../ui/Panel';
import { Metric } from '../ui/Metric';
import type { PlasticityStatus } from '../../types';

interface PlasticityPanelProps {
  plasticity: PlasticityStatus;
}

export function PlasticityPanel({ plasticity }: PlasticityPanelProps) {
  // Safe defaults
  const ttt = plasticity?.ttt;
  const shadow = plasticity?.shadow;
  
  const tttEnabled = ttt?.enabled ?? true;
  const updatesThisConv = ttt?.updates_this_conversation ?? 0;
  const totalUpdates = ttt?.total_updates ?? 0;
  
  const shadowRunning = shadow?.running ?? false;
  const shadowReplays = shadow?.denoising_events ?? 0;
  const shadowUpdates = shadow?.triad_updates ?? 0;
  const dreams = shadow?.dreams_generated ?? 0;

  return (
    <Panel 
      title="Plasticity" 
      badge={{ text: tttEnabled ? 'TTT ACTIVE' : 'FROZEN', variant: tttEnabled ? 'warning' : 'info' }}
    >
      <div className="grid grid-cols-2 gap-3">
        <Metric
          label="TTT Updates (conv)"
          value={updatesThisConv}
          tooltip="Fast Weight updates applied during this specific conversation."
          size="md"
        />
        <Metric
          label="TTT Total"
          value={totalUpdates}
          tooltip="Total lifetime Fast Weight updates across all conversations."
          size="md"
        />
        <Metric
          label="Shadow Replays"
          value={shadowReplays}
          tooltip="Total episodic memories replayed by the Shadow Thread."
          size="md"
        />
        <Metric
          label="Online Updates"
          value={shadowUpdates}
          tooltip="Gradient updates applied to LoRA adapters from replayed memories."
          size="md"
        />
      </div>

      <div className="mt-3 pt-3 border-t border-[var(--border)] grid grid-cols-2 gap-2">
        <div className="text-[10px] text-[var(--text-muted)]">
          <span className="text-purple-400 font-semibold">{dreams}</span> Dreams generated
        </div>
        <div className="text-[10px] text-[var(--text-muted)]">
          <span className={shadowRunning ? "text-green-400 font-semibold" : "text-yellow-400 font-semibold"}>
            {shadowRunning ? "Running" : "Paused"}
          </span> Shadow Thread
        </div>
      </div>
    </Panel>
  );
}
