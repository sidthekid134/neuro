import pytest
from src.core.user_model import UserStateMatrix

def test_narrative_relevance_tau():
    user_model = UserStateMatrix()
    
    # High Trust + Curiosity = Low Tau (Sponge Mode)
    tau_sponge = user_model.get_narrative_relevance_tau(
        fatigue=0.1,
        curiosity=1.0,
        trust=1.0
    )
    assert tau_sponge < 1.0
    
    # High Fatigue = High Tau (Survival Mode)
    tau_survival = user_model.get_narrative_relevance_tau(
        fatigue=1.0,
        curiosity=0.5,
        trust=0.5
    )
    assert tau_survival > 1.0
    
    # Check clamping
    tau_clamped = user_model.get_narrative_relevance_tau(
        fatigue=100.0,
        curiosity=0.0,
        trust=0.0
    )
    assert tau_clamped <= 10.0
