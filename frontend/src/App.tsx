import { useWebSocket } from './hooks/useWebSocket';
import { Header } from './components/Header';
import { Chat } from './components/Chat';
import { HomeostasisPanel } from './components/panels/HomeostasisPanel';
import { EndocrinePanel } from './components/panels/EndocrinePanel';
import { HybridEnginePanel } from './components/panels/HybridEnginePanel';
import { SensationPanel } from './components/panels/SensationPanel';
import { EgoTraumaPanel } from './components/panels/EgoTraumaPanel';
import { PlasticityPanel } from './components/panels/PlasticityPanel';
import { ModelInfoPanel } from './components/panels/ModelInfoPanel';
import { ShadowThreadPanel } from './components/panels/ShadowThreadPanel';
import { MetabolismPanel } from './components/panels/MetabolismPanel';

function App() {
  const {
    connected,
    status,
    messages,
    lastInteraction,
    isGenerating,
    totalTokens,
    sendChat,
    sendCommand,
  } = useWebSocket();

  if (!status) {
    return (
      <div className="min-h-screen bg-[var(--bg)] flex items-center justify-center">
        <div className="text-center">
          <div className="w-8 h-8 border-2 border-[var(--accent)] border-t-transparent rounded-full animate-spin mx-auto mb-4" />
          <p className="text-[var(--text-dim)] text-sm">Connecting to Neuro Mark IV...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="h-screen bg-[var(--bg)] flex flex-col overflow-hidden font-sans text-[var(--text)]">
      <Header connected={connected} status={status} />
      
      <main className="flex-1 flex gap-4 p-4 min-h-0 overflow-hidden">
        {/* Left Sidebar: Core Systems */}
        <aside className="w-[340px] flex-shrink-0 flex flex-col gap-4 overflow-y-auto pr-1 custom-scrollbar">
          <HybridEnginePanel 
            hybridEngine={status.hybrid_engine} 
            ssm={status.ssm}
          />
          
          <MetabolismPanel homeostasis={status.homeostasis} />

          <EndocrinePanel endocrine={status.endocrine} />
          
          <HomeostasisPanel 
            homeostasis={status.homeostasis} 
            state={status.state} 
          />
        </aside>

        {/* Center: Chat */}
        <section className="flex-1 min-w-0 flex flex-col bg-[var(--surface)] rounded-xl border border-[var(--border)] overflow-hidden shadow-xl">
          <Chat
            messages={messages}
            isGenerating={isGenerating}
            totalTokens={totalTokens}
            onSendMessage={sendChat}
            onSendCommand={sendCommand}
            connected={connected}
          />
        </section>

        {/* Right Sidebar: Sensing & Learning */}
        <aside className="w-[340px] flex-shrink-0 flex flex-col gap-4 overflow-y-auto pl-1 custom-scrollbar">
          <ShadowThreadPanel shadow={status.plasticity.shadow} />
          
          <SensationPanel 
            sensation={status.sensation} 
            lastInteraction={lastInteraction} 
          />
          
          <EgoTraumaPanel 
            ego={status.ego} 
            trauma={status.trauma}
            lastInteraction={lastInteraction}
          />
          
          <PlasticityPanel plasticity={status.plasticity} />
          
          <ModelInfoPanel status={status} />
        </aside>
      </main>
    </div>
  );
}

export default App;
