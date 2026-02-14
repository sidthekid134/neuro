import { useEffect, useRef, useState, useCallback } from 'react';
import type { SystemStatus, InteractionMetadata, ChatMessage } from '../types';

interface UseWebSocketReturn {
  connected: boolean;
  status: SystemStatus | null;
  messages: ChatMessage[];
  lastInteraction: InteractionMetadata | null;
  isGenerating: boolean;
  totalTokens: number;
  sendChat: (message: string) => void;
  sendCommand: (command: string) => void;
}

const DEFAULT_STATUS: SystemStatus = {
  state: {
    running: false,
    generating_response: false,
    last_activity_time: 0,
    startup_time: null,
    uptime_seconds: 0,
  },
  homeostasis: {
    status: 'NORMAL',
    metabolic_load: 0,
    glucose: 1.0,
    recent_perplexity: 0,
    token_count: 0,
    daydreaming: false,
  },
  endocrine: {
    dopamine: 0,
    cortisol: 0,
    serotonin: 0.5,
    oxytocin: 0,
    last_valence: 0,
    modulated_temperature: 0.7,
    modulated_entropy_threshold: 2.0,
    modulated_kl_penalty: 0.1,
    memorability_modifier: 1.0,
    base_temperature: 0.7,
    base_entropy_threshold: 2.0,
    base_kl_penalty: 0.1,
    ssm_gate_modifier: 0,
    identity_permeability: 0,
  },
  hybrid_engine: {
    entropy_monitor: {
      alpha: 0,
      mean_entropy: 0,
      samples: 0,
      threshold: 2.0,
    },
    ssm_stream: null,
    transformer_stream: null,
    gating: {
      system2_activation_rate: 0,
      total_activations: 0,
      system2_generations: 0,
      system1_generations: 0,
      total_cost: 0,
    },
  },
  ssm: {
    state_manager: {
      saturation: 0,
      gate_openness: 0,
      state_dim: 0,
    },
    proprioception: {
      ssm_saturation_feeling: 'normal' as const,
      transformer_latency_feeling: 'normal' as const,
      transformer_latency_ms: 0,
      ssm_saturation: 0,
    },
  },
  sensation: {
    gradient_sensor: {
      running_grad_average: 0,
      samples: 0,
      trauma_threshold: 5.0,
    },
    kalman_damper: {
      current_confidence: 0,
      learn_count: 0,
      reject_count: 0,
      base_lr: 0.001,
    },
    discovery: {
      total_discoveries: 0,
      internal: 0,
      social: 0,
      external: 0,
    },
  },
  ego: {
    last_kl: 0,
    penalty_count: 0,
    check_count: 0,
    kl_penalty_weight: 0.1,
    kl_max_divergence: 1.0,
    immune_rejections: 0,
  },
  trauma: {
    total_fractures: 0,
    unintegrated: 0,
    integrated: 0,
  },
  memory: {
    episodes: 0,
  },
  plasticity: {
    ttt: {
      updates_this_conversation: 0,
      total_updates: 0,
      enabled: true,
    },
    shadow: {
      running: false,
      triad_updates: 0,
      denoising_events: 0,
      projector_loss: 0,
      dreams_generated: 0,
      traumas_healed: 0,
    },
  },
  user_model: {
    current_state: 'Neutral',
    goal_state: 'Unknown',
    tau: 1.0,
  },
  chrono: {
    subjective_time_rate: 1.0,
    prediction_horizon: 10,
    entropy_clock: 0,
  },
};

export function useWebSocket(): UseWebSocketReturn {
  const [connected, setConnected] = useState(false);
  const [status, setStatus] = useState<SystemStatus | null>(DEFAULT_STATUS);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [lastInteraction, setLastInteraction] = useState<InteractionMetadata | null>(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [totalTokens, setTotalTokens] = useState(0);
  
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimeoutRef = useRef<number | null>(null);

  const connect = useCallback(() => {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${protocol}//${window.location.host}/ws`);

    ws.onopen = () => {
      setConnected(true);
      addSystemMessage('Connected to Neuro Living Model (Mark III)');
    };

    ws.onclose = () => {
      setConnected(false);
      addSystemMessage('Disconnected. Reconnecting...');
      reconnectTimeoutRef.current = window.setTimeout(connect, 2000);
    };

    ws.onerror = () => {
      ws.close();
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        handleMessage(msg);
      } catch (e) {
        console.error('Failed to parse message:', e);
      }
    };

    wsRef.current = ws;
  }, []);

  const addSystemMessage = (content: string) => {
    setMessages(prev => [...prev, { role: 'system', content, timestamp: Date.now() }]);
  };

  const handleMessage = (msg: { type: string; data: any; timestamp: number }) => {
    switch (msg.type) {
      case 'status':
        setStatus(msg.data);
        break;
        
      case 'history':
        if (Array.isArray(msg.data)) {
          setMessages(msg.data.map((m: any) => ({
            role: m.role,
            content: m.content,
            metadata: m.metadata,
            timestamp: Date.now(),
          })));
          if (msg.data.length > 0) {
            addSystemMessage('Session history restored.');
          }
        }
        break;
        
      case 'interaction':
        setIsGenerating(false);
        setLastInteraction(msg.data);
        if (msg.data.tokens_generated) {
          setTotalTokens(prev => prev + msg.data.tokens_generated);
        }
        setMessages(prev => [...prev, {
          role: 'assistant',
          content: msg.data.response,
          metadata: msg.data,
          timestamp: msg.timestamp * 1000,
        }]);
        break;
        
      case 'generating':
        setIsGenerating(true);
        break;
        
      case 'ego':
        addSystemMessage(
          `Ego Integrity: ${msg.data.integrity} | KL: ${(msg.data.kl_divergence || 0).toFixed(4)} ` +
          `(max: ${(msg.data.max_allowed || 0).toFixed(2)}) | ` +
          `Penalty: ${(msg.data.penalty || 0).toFixed(4)}`
        );
        break;
        
      case 'feedback':
        const r = msg.data.rating || 0;
        const sign = r > 0 ? '+' : '';
        addSystemMessage(
          msg.data.applied
            ? `Feedback applied: ${sign}${r.toFixed(1)} (endocrine updated)`
            : 'No pending response to provide feedback for.'
        );
        break;
        
      case 'new_conversation':
        setMessages([]);
        setTotalTokens(0);
        addSystemMessage('New conversation started. Working memory cleared, TTT weights reset.');
        break;
        
      case 'error':
        addSystemMessage(`Error: ${msg.data.message}`);
        break;
    }
  };

  const sendChat = useCallback((message: string) => {
    if (!wsRef.current || !connected) return;
    
    setMessages(prev => [...prev, { role: 'user', content: message, timestamp: Date.now() }]);
    wsRef.current.send(JSON.stringify({ action: 'chat', message }));
  }, [connected]);

  const sendCommand = useCallback((command: string) => {
    if (!wsRef.current || !connected) return;
    
    addSystemMessage(`> ${command}`);
    wsRef.current.send(JSON.stringify({ action: 'command', command }));
  }, [connected]);

  useEffect(() => {
    connect();
    
    return () => {
      if (reconnectTimeoutRef.current) {
        clearTimeout(reconnectTimeoutRef.current);
      }
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, [connect]);

  return {
    connected,
    status,
    messages,
    lastInteraction,
    isGenerating,
    totalTokens,
    sendChat,
    sendCommand,
  };
}
