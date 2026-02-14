interface AlphaGaugeProps {
  alpha: number; // 0 to 1
}

export function AlphaGauge({ alpha }: AlphaGaugeProps) {
  const s1Width = Math.max(5, (1 - alpha) * 100);
  const s2Width = Math.max(0, alpha * 100);

  return (
    <div className="relative w-full h-8 bg-[#1a2236] rounded-md overflow-hidden mt-2.5">
      {/* System 1 Zone */}
      <div
        className="absolute top-0 left-0 h-full flex items-center justify-center text-[10px] font-semibold transition-all duration-500 bg-cyan-500/25 text-cyan-400 border-r-2 border-cyan-400"
        style={{ width: `${s1Width}%` }}
      >
        {s2Width < 5 ? 'S1 Habitual' : 'S1'}
      </div>
      
      {/* System 2 Zone */}
      <div
        className="absolute top-0 right-0 h-full flex items-center justify-center text-[10px] font-semibold transition-all duration-500 bg-purple-500/25 text-purple-400"
        style={{ width: `${s2Width}%` }}
      >
        {s2Width >= 5 ? (s2Width > 30 ? 'S2 Reflective' : 'S2') : ''}
      </div>
    </div>
  );
}
