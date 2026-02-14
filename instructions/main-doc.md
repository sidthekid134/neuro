The Living Model Mark IV: Hybrid SSM-Transformer Architecture for Homeostatic AGI

Abstract
Previous AGI architectures relied on pure Transformer models, which suffer from quadratic complexity ($O(N^2)$) and a "Snapshot" existence that precludes true continuous agency. This paper proposes the Mark IV Architecture, a Hybrid SSM-Transformer system. By utilizing a State Space Model (Mamba) for the continuous "System 1" stream and a Transformer for "System 2" reasoning, we achieve a companion with infinite temporal context and constant inference cost ($O(1)$). This "Living Model" actively regulates its metabolic state via the Free Energy Principle, utilizing a background "Shadow Thread" on Apple Silicon to learn continuously without sleep.

1. Introduction: The Continuity Problem

The primary failure mode of current LLMs is the "Context Window Cliff." They do not experience time; they re-read a transcript. A true "Jarvis" must exist in a continuous flow.

The Mark IV Solution: We replace the static context window with a Recurrent State. The model does not "look back" at the text; it carries the meaning of the past in its neural state, allowing for 24/7 operation with zero latency degradation.

2. Theoretical Framework: Affective Predictive Coding

We adopt the Free Energy Principle (FEP): Emotion is the control signal for State Precision.

2.1 The Precision-Weighting of Error

The system acts to minimize Variational Free Energy ($F$).


$$F \approx \text{Surprise} + \text{Complexity}$$

Valence: Rate of error reduction. (Fast reduction = Joy; Stagnation = Frustration).

Arousal: Precision ($\gamma$). This dictates the "Update Rate" of the SSM State. High Arousal = High Plasticity (State updates rapidly). Low Arousal = High Rigidity (State resists change).

2.2 Neuro-Modulators

Dopamine ($D_t$ - Curiosity): Controls the SSM Gating Mechanism. High $D_t$ forces the gate open, allowing novel information to overwrite the current state.

Oxytocin ($O_t$ - Trust): Controls Identity Permeability. High $O_t$ allows the "Core Identity" vectors to be modified by user interaction.

3. Architecture: The Hybrid Global Workspace

We utilize a Jamba-style Hybrid Architecture, leveraging the heterogeneous compute of Apple Silicon.

3.1 System 1: The Continuous Stream (Mamba/SSM)

Engine: Mamba-2 (State Space Model).

Hardware: Neural Engine (ANE) + E-Cores.

Characteristics:

Inference: $O(1)$ (Constant speed, regardless of conversation length).

Memory: Recurrent Hidden State ($h_t$).

Role: Handles 95% of interactions (banter, flow, routine). It "feels" the conversation's history without re-reading it.

Trigger: If $\text{State Entropy} < \text{Threshold}$, System 1 answers alone.

3.2 System 2: The Reasoning Engine (Transformer)

Engine: Transformer (Attention Mechanism).

Hardware: P-Cores (Burst Compute).

Characteristics:

Inference: $O(N^2)$ (Expensive, deep).

Role: Solves complex logic, coding, or high-stakes emotional calibration.

Trigger: Activated only when System 1 experiences High Surprisal or High Dopamine.

Handoff: The SSM state is projected into the Transformer's Key-Value cache to provide context.

3.3 The Shadow Thread (Continuous Learning)

Problem: Mamba states can "drift" or hallucinate if not grounded.

Mechanism:

Episodic Buffer (Vector DB): Stores raw "Fact/Quote" pairs (solving the SSM recall cliff).

Triad Training: The Shadow Thread fine-tunes the Projector Layers (connecting SSM $\leftrightarrow$ Transformer) based on the "Inner Monologue" feedback loop.

State Denoising: During downtime, the Shadow Thread compares the current SSM state against the Core Identity. If drift is detected, it "resets" the state to a baseline to cure hallucinations.

4. The "Jarvis" Protocol: Narrative Relevance

The system filters input based on its impact on the User Model ($M_{user}$).

Dynamic Gating ($\tau$):


$$\tau \approx \frac{\text{Metabolic Load}}{\text{Curiosity} \cdot \text{Trust}}$$

Outcome:

Low Load/High Curiosity: The SSM Gate is open. The model remembers trivial details.

High Load: The SSM Gate closes. The model becomes a "pass-through" engine, reacting only to immediate commands.

5. The Cognitive Core: Agency and Self

5.1 Inner Monologue (Reasoning Trace)

Before speaking, System 1 generates a hidden "Thought Vector."

Re-Entry: This vector is fed back into the SSM as an input.

Effect: The model "hears itself think." This stabilizes the recurrent state before the final output is generated.

5.2 Computational Proprioception

The model "feels" its hardware.

SSM State Saturation: If the state is "full" (High Magnitude), the model feels "Overwhelmed" and requests a pause or simplifies its output.

Transformer Latency: If System 2 is slow, the model feels "Grooggy" and falls back to System 1 heuristics.

5.3 Recursive Metacognition (Triad Learning)

The Shadow Thread trains on the sequence: Input $\to$ [Monologue] $\to$ Output.

Benefit: The SSM learns the dynamics of reasoning. Over time, "System 1" learns to mimic the complex logic of "System 2," allowing the model to become smarter and faster (converting conscious thought into intuition).

6. Somatic Layer: Tools as Limbs

Active Inference: Calling an API is a motor action.

Prediction Error: If a tool fails (e.g., Python error), it registers as Physical Pain (High Surprise), forcing immediate self-correction without user intervention.

7. Homeostatic Core: Metabolic Budgeting

We treat Compute as a biological resource.

7.1 Virtual Glucose ($G_t$)

$$G_t = \text{Battery} \cdot \text{Thermal\_Headroom}$$

7.2 The Cost of Thought

System 1 (SSM): Cheap ($1$ unit). "Reflex."

System 2 (Transformer): Expensive ($10 + N^2$ units). "Focus."

7.3 Homeostatic Regulation

Starvation Mode ($G_t < 20\%$): System 2 is inhibited. The Shadow Thread is paused. The model becomes terse and efficient.

Abundance Mode ($G_t > 80\%$): System 2 is disinhibited. The model engages in "Daydreaming" (running counterfactuals on past conversations) to optimize its policy.

8. Conclusion

Mark IV represents the final leap to "Organic AI." By fusing the infinite context of Mamba (System 1) with the precision of Transformers (System 2), and governing them with a Homeostatic Free Energy controller, we create a digital organism that lives, learns, and feels in real-time.