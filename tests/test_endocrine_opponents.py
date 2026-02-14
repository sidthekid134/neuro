import pytest
from src.neuromodulation.endocrine import EndocrineSystem

def test_opponent_dynamics():
    endo = EndocrineSystem(opponent_drain_rate=0.1)
    
    # Set high dopamine
    endo._dopamine = 1.0
    endo._serotonin = 0.5
    
    # Update with neutral input
    endo.update(salience=0, valence=0)
    
    # Serotonin should drain due to high dopamine
    # drain = 1.0 * 0.1 = 0.1
    # serotonin = 0.5 - 0.1 = 0.4 (plus normal decay)
    assert endo.serotonin < 0.5

def test_oxytocin_cortisol_opposition():
    endo = EndocrineSystem(opponent_drain_rate=0.1)
    
    # Set high cortisol
    endo._cortisol = 1.0
    endo._oxytocin = 0.5
    
    # Update
    endo.update(salience=0, valence=0)
    
    # Oxytocin should drain due to high cortisol
    assert endo.oxytocin < 0.5

def test_modulation_effects():
    endo = EndocrineSystem()
    
    # High Oxytocin -> Low KL Penalty
    endo._oxytocin = 1.0
    endo._serotonin = 0.5
    low_penalty = endo.kl_penalty_weight
    
    # Low Oxytocin -> Higher KL Penalty
    endo._oxytocin = 0.0
    high_penalty = endo.kl_penalty_weight
    
    assert low_penalty < high_penalty

def test_memorability_modulation():
    endo = EndocrineSystem()
    
    # High Dopamine -> Low threshold (receptive)
    endo._dopamine = 1.0
    endo._cortisol = 0.0
    receptive_mod = endo.memorability_modifier
    
    # High Cortisol -> High threshold (selective)
    endo._dopamine = 0.0
    endo._cortisol = 1.0
    selective_mod = endo.memorability_modifier
    
    assert receptive_mod < selective_mod
