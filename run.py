#!/usr/bin/env python3
"""
Neuro Living Model - CLI Entry Point

Simple async CLI that runs the Living Model organism with the
full Dual-Process Homeostatic Architecture.

Usage:
    python run.py [--log-level DEBUG|INFO|WARNING|ERROR]

Commands during conversation:
    /status  - Show full system status
    /sleep   - Force a 3-phase sleep cycle
    /new     - Start a new conversation
    /ego     - Check ego integrity (KL divergence)
    /exit    - Shut down
"""

import asyncio
import logging
import signal
import sys
import os

# Ensure the project root is in the python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


async def run_cli():
    """Run the organism with a simple async CLI."""
    from src.core.organism import Organism
    from src.neuromodulation.reward import parse_feedback_command

    logger = logging.getLogger(__name__)

    # Create and start the organism
    logger.info("Initializing Neuro Living Model...")
    organism = Organism()
    await organism.start()

    print("\n" + "=" * 60)
    print("  NEURO LIVING MODEL - Dual-Process Homeostatic Architecture")
    print("=" * 60)
    print("Commands: /status, /sleep, /new, /ego, /feedback good|bad, /exit")
    print("=" * 60 + "\n")

    try:
        while organism.state.running:
            # Get user input (run in thread to not block event loop)
            user_input = await asyncio.to_thread(input, "\nYou: ")

            if not user_input.strip():
                continue

            cmd = user_input.strip().lower()

            # --- Command handling ---
            if cmd in ['exit', 'quit', '/exit', '/quit']:
                break

            if cmd == '/new':
                organism.new_conversation()
                print("New conversation started. Working memory cleared, TTT weights reset.")
                continue

            if cmd == '/status':
                status = organism.get_status()
                _print_status(status)
                continue

            if cmd == '/sleep':
                print("Entering 3-phase sleep cycle...")
                result = await organism.force_sleep()
                if result:
                    print(f"Sleep cycle complete ({result.get('duration', 0):.1f}s)")
                    print(f"  Phase 1 (Replay):  {result.get('phase1_replayed', 0)} episodes")
                    print(f"  Phase 2 (Train):   {result.get('phase2_training_samples', 0)} samples, "
                          f"loss={result.get('phase2_training_loss', 0):.4f}")
                    print(f"  Phase 2 (Ego KL):  {result.get('phase2_ego_kl', 0):.4f}")
                    print(f"  Phase 2 (Pruned):  {result.get('phase2_memories_pruned', 0)} memories")
                    print(f"  Phase 3 (Dreams):  {result.get('phase3_dreams_generated', 0)}")
                    print(f"  Phase 3 (Trauma):  {result.get('phase3_traumas_processed', 0)} processed, "
                          f"{result.get('phase3_traumas_integrated', 0)} integrated")
                    print(f"  Grogginess:        {result.get('grogginess_tokens', 0)} tokens")
                else:
                    print("Sleep cycle completed (no details available)")
                continue

            if cmd == '/ego':
                if organism.ego_anchor:
                    report = organism.ego_anchor.check_integrity()
                    print(f"Ego Integrity: {report['integrity']}")
                    print(f"  KL Divergence: {report['kl_divergence']:.4f} "
                          f"(max allowed: {report['max_allowed']:.2f})")
                    print(f"  Penalty: {report['penalty']:.4f}")
                    print(f"  Checks: {report['check_count']}, "
                          f"Penalties applied: {report['penalty_count']}")
                continue

            if cmd.startswith('/feedback'):
                rating = parse_feedback_command(user_input)
                if rating is not None:
                    success = await organism.apply_feedback(rating)
                    if success:
                        print(f"Feedback applied: {'+' if rating > 0 else ''}{rating:.1f}")
                    else:
                        print("No pending response to provide feedback for.")
                else:
                    print("Usage: /feedback good|bad|great|wrong|+1|-1|0.5")
                continue

            # --- Normal conversation ---
            result = await organism.process_input(user_input)

            # Display response
            print(f"\nNeuro: {result['response']}")

            # Display internal state
            _print_internal_state(result)

    except KeyboardInterrupt:
        print("\n\nShutting down...")
    finally:
        await organism.stop()
        print("Neuro Living Model offline.")


def _print_internal_state(result: dict):
    """Print concise internal state after a response."""
    alpha = result.get('avg_alpha', 0)
    s2_count = result.get('system2_activations', 0)
    tokens = result.get('tokens_generated', 0)
    entropy = result.get('avg_entropy', 0)

    gt = result.get('gradient_topology', {})
    deficit = gt.get('deficit_type', 'none')
    is_trauma = gt.get('is_trauma', False)

    kalman = result.get('kalman', {})
    k_gain = kalman.get('gain', 0)
    confidence = kalman.get('confidence', 0)

    discovery = result.get('discovery', {})
    discovery_mode = discovery.get('mode', 'none')

    homeo = result.get('homeostasis', {})
    pressure = homeo.get('sleep_pressure', 0)
    status = homeo.get('status', 'unknown')

    salience = result.get('salience', 0.0)
    memorability = result.get('memorability', 0.0)
    episode_id = result.get('episode_id')

    parts = []
    parts.append(f"[{tokens}tok")
    parts.append(f"alpha={alpha:.2f}")
    parts.append(f"S2={s2_count}")
    parts.append(f"H={entropy:.2f}")
    
    # Amygdala signals
    parts.append(f"sal={salience:.2f}")
    parts.append(f"mem={memorability:.2f}")
    if episode_id:
        parts.append("[SAVED]")
    
    if deficit != "none":
        parts.append(f"deficit={deficit}")
    if is_trauma:
        parts.append("TRAUMA!")
    parts.append(f"K={k_gain:.2f}")
    parts.append(f"conf={confidence:.2f}")
    if discovery_mode != "none":
        parts.append(f"discovery={discovery_mode}")
    parts.append(f"{status}")
    parts.append(f"pressure={pressure:.1f}")
    parts.append("]")

    print(" ".join(parts))


def _print_status(status: dict):
    """Print detailed system status."""
    print("\n--- System Status ---")

    # State
    state = status.get('state', {})
    print(f"Running: {state.get('running')}, Sleeping: {state.get('sleeping')}")
    uptime = state.get('uptime_seconds', 0)
    print(f"Uptime: {uptime:.0f}s")

    # Homeostasis
    homeo = status.get('homeostasis', {})
    print(f"\nHomeostasis:")
    print(f"  Status: {homeo.get('status')}")
    print(f"  Sleep Pressure: {homeo.get('sleep_pressure', 0):.2f}")
    print(f"  Recent Perplexity: {homeo.get('recent_perplexity', 0):.2f}")

    # Dual Process
    dp = status.get('dual_process', {})
    if dp:
        em = dp.get('entropy_monitor', {})
        gating = dp.get('gating', {})
        print(f"\nDual Process:")
        print(f"  Current Alpha: {em.get('alpha', 0):.3f}")
        print(f"  Mean Entropy: {em.get('mean_entropy', 0):.3f}")
        print(f"  S2 Activation Rate: {gating.get('system2_activation_rate', 0):.1%}")
        print(f"  Grogginess Remaining: {em.get('grogginess_remaining', 0)} tokens")

    # Sensation
    sensation = status.get('sensation', {})
    if sensation:
        kalman = sensation.get('kalman_damper', {})
        discovery = sensation.get('discovery', {})
        print(f"\nSensation:")
        print(f"  Confidence: {kalman.get('current_confidence', 0):.3f}")
        print(f"  Error Baseline: {kalman.get('error_baseline', 0):.4f}")
        print(f"  Learn/Reject: {kalman.get('learn_count', 0)}/{kalman.get('reject_count', 0)}")
        print(f"  Discoveries: {discovery.get('total_discoveries', 0)} "
              f"(int={discovery.get('internal', 0)}, "
              f"soc={discovery.get('social', 0)}, "
              f"ext={discovery.get('external', 0)})")

    # Ego
    ego = status.get('ego', {})
    if ego:
        print(f"\nEgo:")
        print(f"  Last KL: {ego.get('last_kl', 0):.4f}")
        print(f"  Penalty Count: {ego.get('penalty_count', 0)}")

    # Trauma
    trauma = status.get('trauma', {})
    if trauma:
        print(f"\nTrauma:")
        print(f"  Fractures: {trauma.get('total_fractures', 0)}")
        print(f"  Unintegrated: {trauma.get('unintegrated', 0)}")
        print(f"  Integrations: {trauma.get('successful_integrations', 0)}")

    # Memory
    memory = status.get('memory', {})
    print(f"\nMemory:")
    print(f"  Episodes: {memory.get('episodes', 0)}")

    # Plasticity
    plasticity = status.get('plasticity', {})
    if plasticity:
        ttt = plasticity.get('ttt', {})
        sleep = plasticity.get('sleep', {})
        print(f"\nPlasticity:")
        print(f"  TTT Updates: {ttt.get('total_updates', 0)} "
              f"(this conv: {ttt.get('updates_this_conversation', 0)})")
        print(f"  Sleep Cycles: {sleep.get('total_sleep_cycles', 0)}")
        print(f"  Training Samples: {sleep.get('total_training_samples', 0)}")

    print("---")


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Neuro Living Model - Dual-Process Homeostatic AI"
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )

    args = parser.parse_args()

    from src.utils.logging_config import setup_logging
    setup_logging(args.log_level)

    asyncio.run(run_cli())


if __name__ == "__main__":
    main()
