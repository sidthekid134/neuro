import { useState, useRef, useEffect } from 'react';
import { Send, Terminal, RotateCcw, Heart, ThumbsUp, ThumbsDown, MessageSquare } from 'lucide-react';
import { TelemetryChip } from './ui/TelemetryChip';
import type { ChatMessage, InteractionMetadata } from '../types';
import { clsx } from 'clsx';

interface ChatProps {
  messages: ChatMessage[];
  isGenerating: boolean;
  totalTokens: number;
  onSendMessage: (message: string) => void;
  onSendCommand: (command: string) => void;
  connected: boolean;
}

export function Chat({ 
  messages, 
  isGenerating, 
  totalTokens, 
  onSendMessage, 
  onSendCommand,
  connected 
}: ChatProps) {
  const [input, setInput] = useState('');
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isGenerating]);

  useEffect(() => {
    if (!isGenerating) {
      inputRef.current?.focus();
    }
  }, [isGenerating]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || !connected || isGenerating) return;

    if (input.startsWith('/')) {
      onSendCommand(input);
    } else {
      onSendMessage(input);
    }
    setInput('');
  };

  const renderTelemetry = (metadata: InteractionMetadata) => {
    const chips: React.ReactNode[] = [];
    
    chips.push(
      <TelemetryChip 
        key="tokens"
        text={`${metadata.tokens_generated} tok`}
        tooltip="Total tokens generated for this response"
      />
    );

    chips.push(
      <TelemetryChip 
        key="alpha"
        text={`α=${metadata.avg_alpha.toFixed(2)}`}
        variant={metadata.avg_alpha > 0.8 ? 'warning' : metadata.avg_alpha > 0.3 ? 'highlight' : 'default'}
        tooltip="Gating scalar α. 0=SSM, 1=Transformer"
      />
    );

    // System Used
    const transformerActive = metadata.transformer_activations > 0;
    chips.push(
      <TelemetryChip 
        key="system"
        text={transformerActive ? "HYBRID" : "SSM"}
        variant={transformerActive ? 'highlight' : 'default'}
        tooltip={transformerActive ? "Transformer Stream Engaged" : "SSM Stream Only"}
      />
    );

    if (metadata.thought_vectors_used > 0) {
      chips.push(
        <TelemetryChip 
          key="thought"
          text={`💭 ${metadata.thought_vectors_used}`}
          variant="highlight"
          tooltip="Inner Monologue (Thought Vectors) Generated"
        />
      );
    }

    chips.push(
      <TelemetryChip 
        key="tau"
        text={`τ=${metadata.tau.toFixed(1)}`}
        tooltip="Dynamic Gating (Tau). Narrative Relevance Filter."
      />
    );

    chips.push(
      <TelemetryChip 
        key="entropy"
        text={`H=${metadata.avg_entropy.toFixed(2)}`}
        variant={metadata.avg_entropy > 2.0 ? 'warning' : 'default'}
        tooltip="Average entropy (uncertainty) of response"
      />
    );

    // Endocrine
    const endo = metadata.endocrine;
    if (endo) {
      if (endo.dopamine > 0.1) {
        chips.push(
          <TelemetryChip 
            key="da"
            text={`DA=${endo.dopamine.toFixed(2)}`}
            variant="dopamine"
            tooltip="Dopamine level (Curiosity)"
          />
        );
      }
      if (endo.cortisol > 0.1) {
        chips.push(
          <TelemetryChip 
            key="cort"
            text={`CORT=${endo.cortisol.toFixed(2)}`}
            variant="norepinephrine"
            tooltip="Cortisol level (Stress)"
          />
        );
      }
      if (Math.abs(endo.serotonin - 0.5) > 0.1) {
        chips.push(
          <TelemetryChip 
            key="5ht"
            text={`5HT=${endo.serotonin.toFixed(2)}`}
            variant="serotonin"
            tooltip="Serotonin level (Satiety)"
          />
        );
      }
    }

    // Valence
    if (metadata.valence > 0.2) {
      chips.push(
        <TelemetryChip 
          key="valence"
          text={`V=+${metadata.valence.toFixed(2)}`}
          variant="valence-pos"
          tooltip="Positive emotional valence (Reward)"
        />
      );
    } else if (metadata.valence < -0.2) {
      chips.push(
        <TelemetryChip 
          key="valence"
          text={`V=${metadata.valence.toFixed(2)}`}
          variant="valence-neg"
          tooltip="Negative emotional valence (Aversion)"
        />
      );
    }

    // SSM Saturation
    if (metadata.ssm_saturation > 0) {
      chips.push(
        <TelemetryChip 
          key="ssm_sat"
          text={`|h|=${metadata.ssm_saturation.toFixed(1)}`}
          tooltip="SSM State Magnitude"
        />
      );
    }

    // Proprioception
    if (metadata.proprioception) {
      if (metadata.proprioception.ssm_saturation_feeling === 'overwhelmed') {
        chips.push(
          <TelemetryChip 
            key="overwhelmed"
            text="OVERWHELMED"
            variant="danger"
            tooltip="SSM State Saturation High"
          />
        );
      }
      if (metadata.proprioception.transformer_latency_feeling === 'groggy') {
        chips.push(
          <TelemetryChip 
            key="groggy"
            text="GROGGY"
            variant="warning"
            tooltip="Transformer Latency High"
          />
        );
      }
    }

    // Gradient
    if (metadata.gradient_topology.deficit_type !== 'none') {
      chips.push(
        <TelemetryChip 
          key="deficit"
          text={`deficit=${metadata.gradient_topology.deficit_type}`}
          variant="warning"
          tooltip="Gradient deficit type detected"
        />
      );
    }
    if (metadata.gradient_topology.is_trauma) {
      chips.push(
        <TelemetryChip 
          key="trauma"
          text="TRAUMA"
          variant="danger"
          tooltip="Traumatic gradient spike detected"
        />
      );
    }

    // Homeostasis
    chips.push(
      <TelemetryChip 
        key="status"
        text={metadata.homeostasis.status}
        tooltip="Homeostatic status"
      />
    );
    chips.push(
      <TelemetryChip 
        key="load"
        text={`L=${metadata.homeostasis.metabolic_load.toFixed(1)}`}
        variant={metadata.homeostasis.metabolic_load > 60 ? 'warning' : 'default'}
        tooltip="Metabolic Load (L_t)"
      />
    );

    return (
      <div className="flex flex-wrap gap-1.5 mt-3 pt-2 border-t border-white/5">
        {chips}
      </div>
    );
  };

  return (
    <div className="flex flex-col h-full bg-[var(--surface)]">
      {/* Header */}
      <div className="flex items-center justify-between px-6 py-4 border-b border-[var(--border)] bg-[var(--surface)]">
        <div className="flex items-center gap-2">
          <MessageSquare className="w-4 h-4 text-[var(--accent)]" />
          <span className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)]">
            Interaction Log
          </span>
        </div>
        <span className="text-xs font-mono text-[var(--text-dim)] bg-[var(--surface-highlight)] px-2 py-1 rounded">
          {totalTokens.toLocaleString()} tokens
        </span>
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-6 space-y-6 min-h-0 scroll-smooth">
        {messages.length === 0 && (
          <div className="flex flex-col items-center justify-center h-full text-[var(--text-muted)] space-y-4">
            <div className="w-16 h-16 rounded-full bg-[var(--surface-highlight)] flex items-center justify-center">
              <Terminal className="w-8 h-8 opacity-50" />
            </div>
            <p className="text-sm">Neuro Mark IV ready.</p>
            <div className="flex gap-2">
              <CommandChip label="/status" onClick={() => onSendCommand('/status')} />
              <CommandChip label="/help" onClick={() => onSendCommand('/help')} />
            </div>
          </div>
        )}
        
        {messages.map((msg, i) => (
          <div key={i} className={clsx(
            'flex flex-col max-w-[90%]',
            msg.role === 'user' ? 'ml-auto items-end' : 'mr-auto items-start',
            msg.role === 'system' && 'mx-auto items-center max-w-full'
          )}>
            <div className={clsx(
              'px-5 py-3.5 text-sm leading-relaxed shadow-sm',
              msg.role === 'user' && 'bg-[var(--accent)] text-white rounded-2xl rounded-tr-sm',
              msg.role === 'assistant' && 'bg-[var(--surface-highlight)] text-[var(--text)] border border-[var(--border)] rounded-2xl rounded-tl-sm',
              msg.role === 'system' && 'bg-transparent border border-dashed border-[var(--border)] text-[var(--text-muted)] text-xs rounded-lg text-center px-4 py-2'
            )}>
              <div className="whitespace-pre-wrap font-sans">{msg.content}</div>
              {msg.role === 'assistant' && msg.metadata && renderTelemetry(msg.metadata)}
            </div>
            <span className="text-[10px] text-[var(--text-muted)] mt-1 px-1">
              {msg.role === 'user' ? 'You' : msg.role === 'assistant' ? 'Neuro' : 'System'}
            </span>
          </div>
        ))}

        {isGenerating && (
          <div className="mr-auto flex items-center gap-3 bg-[var(--surface-highlight)] border border-[var(--border)] rounded-2xl rounded-tl-sm px-5 py-4">
            <div className="flex gap-1">
              <div className="w-2 h-2 bg-[var(--accent)] rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
              <div className="w-2 h-2 bg-[var(--accent)] rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
              <div className="w-2 h-2 bg-[var(--accent)] rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
            </div>
            <span className="text-xs text-[var(--text-muted)]">Thinking...</span>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Footer */}
      <div className="flex-none border-t border-[var(--border)] bg-[var(--surface)] p-4 space-y-3 z-10">
        {/* Command Bar */}
        <div className="flex flex-wrap gap-2 overflow-x-auto pb-1 no-scrollbar">
          <CommandButton icon={Terminal} label="/status" onClick={() => onSendCommand('/status')} />
          <CommandButton icon={RotateCcw} label="/new" onClick={() => onSendCommand('/new')} />
          <CommandButton icon={Heart} label="/ego" onClick={() => onSendCommand('/ego')} />
          <CommandButton icon={ThumbsUp} label="+1" onClick={() => onSendCommand('/feedback good')} />
          <CommandButton icon={ThumbsDown} label="-1" onClick={() => onSendCommand('/feedback bad')} />
        </div>

        {/* Input */}
        <form onSubmit={handleSubmit} className="relative group">
          <input
            ref={inputRef}
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Send a message or command..."
            disabled={isGenerating || !connected}
            className="w-full bg-[var(--surface-highlight)] border border-[var(--border)] rounded-xl pl-4 pr-12 py-3.5 text-sm text-[var(--text)] placeholder-[var(--text-muted)] outline-none focus:border-[var(--accent)] focus:ring-1 focus:ring-[var(--accent)] transition-all disabled:opacity-50"
          />
          <button
            type="submit"
            disabled={isGenerating || !connected || !input.trim()}
            className="absolute right-2 top-1/2 -translate-y-1/2 p-2 bg-[var(--accent)] hover:bg-blue-600 disabled:bg-[var(--surface)] disabled:text-[var(--text-muted)] rounded-lg text-white transition-colors"
          >
            <Send className="w-4 h-4" />
          </button>
        </form>
      </div>
    </div>
  );
}

function CommandButton({ 
  icon: Icon, 
  label, 
  onClick 
}: { 
  icon: React.ElementType; 
  label: string; 
  onClick: () => void;
}) {
  return (
    <button
      onClick={onClick}
      className="flex items-center gap-1.5 bg-[var(--surface-highlight)] hover:bg-[var(--border)] border border-[var(--border)] hover:border-[var(--text-dim)] rounded-md px-2.5 py-1.5 text-[11px] font-medium text-[var(--text-dim)] hover:text-[var(--text)] transition-all whitespace-nowrap"
    >
      <Icon className="w-3 h-3" />
      {label}
    </button>
  );
}

function CommandChip({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button 
      onClick={onClick}
      className="text-xs bg-[var(--surface-highlight)] hover:bg-[var(--border)] text-[var(--accent)] px-2 py-1 rounded border border-[var(--border)] transition-colors"
    >
      {label}
    </button>
  );
}
