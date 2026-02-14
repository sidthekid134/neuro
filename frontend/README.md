# Neuro Living Model - React Dashboard

Modern React frontend for the Neuro Living Model, providing a rich visual interface to monitor and interact with the homeostatic dual-process AI system.

## Features

- **Real-time WebSocket updates** - Live streaming of all system state
- **Rich tooltips** - Detailed explanations for every metric
- **Responsive panels** - Visual indicators for each subsystem:
  - Homeostasis (Sleep Pressure, Perplexity)
  - Endocrine System (Dopamine, Norepinephrine, Serotonin, Valence)
  - Dual Process (System 1/2 gating, Alpha, Entropy)
  - Sensation & Discovery (Kalman Gain, Gradient Topology, Discovery Mode)
  - Ego & Trauma (KL Divergence, Identity drift, Trauma fractures)
  - Plasticity (TTT updates, Sleep cycles, Training samples)
  - Context & Memory (Context usage, Episode count)
  - Model Architecture (Learning status, Key parameters)
- **Chat interface** with rich telemetry chips per response
- **Command bar** for system controls (/status, /sleep, /new, /ego, feedback)

## Development

```bash
# Install dependencies
npm install

# Start development server (proxies to backend at localhost:8000)
npm run dev

# Build for production
npm run build
```

## Production

The built `dist/` folder is automatically served by the FastAPI backend when present. Just run:

```bash
npm run build
```

Then start the backend with `python run_dashboard.py` and the React app will be served.

## Architecture

- **Vite 5** - Fast build tooling
- **React 19** - UI framework
- **TypeScript** - Type safety
- **Tailwind CSS** - Utility-first styling
- **Radix UI** - Accessible tooltip primitives
- **Lucide React** - Icon library
- **Recharts** - Charting (available for future visualizations)

## File Structure

```
src/
├── components/
│   ├── ui/           # Reusable UI primitives
│   │   ├── Panel.tsx
│   │   ├── Metric.tsx
│   │   ├── ProgressBar.tsx
│   │   ├── HormoneBar.tsx
│   │   ├── ValenceGauge.tsx
│   │   ├── AlphaGauge.tsx
│   │   ├── ModulatedParam.tsx
│   │   ├── TelemetryChip.tsx
│   │   └── Tooltip.tsx
│   ├── panels/       # Dashboard panels
│   │   ├── HomeostasisPanel.tsx
│   │   ├── EndocrinePanel.tsx
│   │   ├── DualProcessPanel.tsx
│   │   ├── SensationPanel.tsx
│   │   ├── EgoTraumaPanel.tsx
│   │   ├── PlasticityPanel.tsx
│   │   ├── ContextInfoPanel.tsx
│   │   ├── ModelInfoPanel.tsx
│   │   └── SleepResultPanel.tsx
│   ├── Chat.tsx      # Chat interface
│   └── Header.tsx    # Top header bar
├── hooks/
│   └── useWebSocket.ts  # WebSocket connection hook
├── types.ts          # TypeScript type definitions
├── App.tsx           # Main app component
├── main.tsx          # Entry point
└── index.css         # Global styles + Tailwind
```
