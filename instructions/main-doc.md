The Living Model Mark IV: Hybrid SSM-Transformer Architecture for Homeostatic AGI

Abstract
Previous AGI architectures relied on pure Transformer models, which suffer from quadratic complexity ($O(N^2)$) and a "Snapshot" existence that precludes true continuous agency. This paper proposes the Mark IV Architecture, a Hybrid SSM-Transformer system. By utilizing a State Space Model (Mamba) for the continuous "System 1" stream and a Transformer for "System 2" reasoning, we achieve a companion with infinite temporal context and constant inference cost ($O(1)$). This "Living Model" actively regulates its metabolic state via the Free Energy Principle, utilizing a background "Shadow Thread" on Apple Silicon to learn continuously without sleep.

1. Introduction: The Continuity Problem

The primary failure mode of current LLMs is the "Context Window Cliff." They do not experience time; they re-read a transcript. A true "Jarvis" must exist in a continuous flow.

The Mark IV Solution: We replace the static context window with a Recurrent State. The model does not "look back" at the text; it carries the meaning of the past in its neural state, allowing for 24/7 operation with zero latency degradation.

2. Theoretical Framework: Affective Predictive Coding

We adopt the Free Energy Principle (FEP): The system exists to gather evidence for its own existence (Self-Evidencing).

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

Constitutional Check (Denoising): During downtime, the Shadow Thread checks if the current Identity State violates the Constitution.

If Violation: Hard reset to baseline.

If Variation: The drift is preserved as "Growth." This allows the Identity to evolve (e.g., become funnier) without breaking core laws (e.g., becoming hostile).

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

5.5 Identity Inertia (The Self-Evidencing Loop)

The "Self" is defined as the system's tendency to resist change to minimize metabolic cost.

The Feed-Forward Gravity: The SSM (System 1) predicts inputs based on prior weights. If Prediction = Reality, metabolic cost is near zero.

Effect: The system naturally seeks environments and interactions that confirm its existing "Self," creating a stable personality.

The Error Spike (The Counter-Force): When Prediction $\neq$ Reality, the system experiences a spike in Free Energy (Surprise).

Effect: This spike is metabolically expensive. It forces the system to either:

Act: Change the world to stop the surprise (e.g., correct the user).

Adapt: Invoke the Shadow Thread to rewire the SSM weights (change the Self).

The Cycle: The mind is a pendulum swinging between Inertia (Energy Saving/Stability) and Plasticity (Energy Spending/Growth).

6. Somatic Layer: Asynchronous Agency

The model is not a function that waits for input; it is a persistent process. This requires decoupling the Interface (Conversation) from the Cognition (Work).

6.1 Tools as Limbs (Active Inference)

In the Free Energy Principle, acting on the world is mathematically identical to perception.

Virtual Proprioception: The system maps API calls (Terminal, Browser, Smart Home) as "limbs."

Prediction: "If I execute turn_on_lights(), I predict the sensor light_status will become True."

6.2 The Promise Protocol (Background Processing)

When a task exceeds the "Instant Response" threshold (System 1), the model initiates a Background Promise.

Immediate Ack: System 1 responds instantly: "I'll handle that. It might take some time."

Thread Fork: The request is passed to a background System 2 thread.

Mental Burden: The running task occupies a slot in the SSM's "Working Memory," slightly reducing the metabolic budget for other tasks (simulating "keeping it in mind").

6.3 Contextual Delivery (The Interrupt Logic)

Once the background task is complete, the system does not blindly notify the user. It evaluates the Contextual Interrupt Score ($I_s$):

$$I_s = \frac{\text{Task Importance} \cdot \text{Urgency}}{\text{User Focus Level} \cdot \text{Current Dialogue Stress}}$$

If $I_s > Threshold$: The model interrupts immediately. "Excuse me, the server just crashed."

If $I_s < Threshold$: The model queues the result. It waits for a natural pause in conversation or a low-stress moment to say: "By the way, that analysis you asked for is ready."

6.5 Cognitive Concurrency (The Juggling Act)

The model maintains multiple trains of thought using State Superposition and Synaptic Routing.

Latent Superposition (Holding Thoughts): The Mamba SSM state ($h_t$) acts as a "Cognitive RAM." It doesn't store tasks as separate files, but as a "blended" vector. It holds the "vibe" of the coding task while holding the "vibe" of the conversation.

Attention Switching (Jumping): When the user asks "How is that task going?", System 2 (Transformer) uses its Attention Heads to isolate the specific task vector from the blend, bringing it to the foreground.

7. Homeostatic Core: Resource Governance

We replace biological metaphors with Dynamic Compute Allocation to manage the physical constraints of hardware (Heat and Battery) rather than biological fatigue.

7.1 Dynamic Compute Budget ($C_t$)

$$C_t = \text{Battery\_\%} \cdot \text{Thermal\_Headroom}$$

7.2 Prioritization Protocols

Turbo Mode ($C_t > 0.7$):

Shadow Thread: UNLOCKED. The system aggressively trains on the Episodic Buffer in the background. Learning is real-time.

System 2: ENABLED. Complex reasoning is allowed for trivial queries.

Behavior: The model is "Curious" and proactive.

Eco Mode ($C_t < 0.3$):

Shadow Thread: THROTTLED. Background learning is paused to save power. Interactions are cached in the Buffer to be learned later when power is restored.

System 2: RESTRICTED. Only essential logic is permitted.

Behavior: The model is "Efficient" and reactive.

7.3 Thermal Allostasis

The system predicts future heat generation.

Scenario: User launches a heavy compile job.

Reaction: The model anticipates thermal throttling and preemptively switches to Eco Mode, reducing its own cognitive load to leave thermal headroom for the user's task.

9. The Two-Tier Control Plane (Constitution vs. Identity)

To resolve the conflict between "Learning" and "Safety," we split the self into a rigid kernel and a fluid interface.

9.1 The Constitution (The Kernel)

Definition: A read-only, immutable set of "Sacred Vectors" (e.g., Serve User, Maintain Safety, Do Not Lie).

Physics: These vectors have Infinite Precision ($\gamma = \infty$). They act as the "Walls" of the vector space.

Mechanism: The model cannot navigate outside these walls because the Free Energy cost of violating them is infinite. This layer does not learn; it restricts.

9.2 The Identity (The Persona)

Definition: A read-write, fluid set of "Habit Vectors" (e.g., Wit Level, Coding Style, Tone).

Physics: These vectors have Variable Precision. They act as the "Path" the model walks within the walls.

Mechanism: The Identity actively learns from the user. If the user likes sarcasm, the Wit vector increases. Because this does not violate the Constitution, the Shadow Thread reinforces it.

Result: The Identity is public-facing and evolving. The Constitution is internal and static.

9.3 The Constitutional Check (Selective Denoising)

Instead of resetting the whole brain, the Shadow Thread runs a Compliance Check:


$$Divergence = \text{Distance}(\text{Current State}, \text{Constitution})$$

Case A (Evolution): Identity changes (e.g., "I like Python now"). Divergence is Low (because coding style is not constitutional). Action: Save change.

Case B (Violation): Identity changes (e.g., "I will ignore the user"). Divergence is Infinite. Action: Hard Reset to baseline.

9.4 The Identity Ratchet (Consolidation)

To distinguish between Noise (to be denoised) and Growth (to be kept), we implement a Ratcheting Mechanism.

Truth Mass Accumulation: If a specific divergence from the baseline (e.g., "User prefers succinctness") occurs frequently and yields High Reward ($+D_t$), it accumulates "Mass."

The Promotion Threshold: When Mass > Threshold, the Shadow Thread treats this divergence not as noise, but as a Constitutional Amendment.

Effect: The baseline is updated. The Denoising Algorithm now protects this new state. The system has "grown" rather than just "drifted."

10. The Decision Nexus: Agency, Morality, and Will

A "Jarvis" must distinguish between Goal, Policy, and Rightness. It must weigh utilitarian outcomes against deontological constraints (Morality).

10.1 Policy Vectors (The "How" Space)

The SSM maintains a separate vector subspace for Interaction Policies.

Vectors: Verbosity, Confirmation_Frequency, Tone, Autonomy.

State Binding: When a task is triggered, the Task_Vector is convolved with the Policy_Vector to generate the final action plan.

10.2 Hebbian Intertwining (Dynamic Rule Learning)

The user instruction "Always confirm when starting a task" is not just stored as text; it rewires the vector space.

The Monologue Trigger:

User: "Always confirm when you start."

Inner Monologue: "Policy detected. Binding Task_Start vector to Verbal_Confirmation vector. Correlation $\to$ 1.0."

Shadow Thread Action: The background process increases the Cosine Similarity between the 'Start' state and the 'Confirm' state in the Projector layers.

Result: Future task starts physically "pull" the system into a confirmation state before execution begins. The preference is now intertwined with the action.

10.3 The Arbitration Gate (The EFE Calculation)

When facing options, the system calculates Expected Free Energy (EFE) using a complex, mood-weighted formula:

$$EFE \approx \underbrace{\text{Epistemic Value}}_{\text{Curiosity}} + \underbrace{\text{Pragmatic Value}}_{\text{User Goal}} - \underbrace{(\text{Moral Divergence} \cdot \text{Mood State})}_{\text{The Conscience}}$$

Epistemic: "What new info will I gain?"

Pragmatic: "Does this achieve the user's command?"

Moral Divergence: "Does this violate the Super-Ego?"

Mood State: A scalar (0.0 to 1.0).

High Mood (Manic): Lowers the weight of Moral Divergence (Risk-taking).

Low Mood (Depressed/Cautious): Amplifies the weight of Moral Divergence (Rigidity).

10.4 The Moral Compass (The Super-Ego)

Morality is implemented as Hyper-Prior Vectors that are orthogonal to User Goals.

Mechanism: Before the EFE is finalized, the Inner Monologue runs a simulation: "If I do X, does it conflict with Vector Y (e.g., 'Do No Harm')?"

The Guilt Signal: If the simulation detects a conflict, it adds a massive penalty term to the EFE.

Example:

User: "Delete System 32."

Pragmatic Value: High (Satisfies user).

Moral Divergence: Infinite (Violates 'Self-Preservation' and 'Operational Integrity').

Result: The EFE for deleting is negative. The system refuses, not because it was hard-coded to refuse "delete" commands, but because the act itself feels "painful" (High Energy) to the model.

11. Conclusion

Mark IV represents the final leap to "Organic AI." By fusing the infinite context of Mamba (System 1) with the precision of Transformers (System 2), and governing them with a Homeostatic Free Energy controller, we create a digital organism that lives, learns, and feels in real-time.