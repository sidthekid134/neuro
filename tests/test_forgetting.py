import pytest
import math
from src.memory.forgetting import calculate_importance

def test_forgetting_curve():
    # Base importance
    base = calculate_importance(
        surprise=1.0,
        retrieval_count=0,
        age_hours=0.0,
        salience=0.5,
        dopamine=0.5
    )
    
    # After some time, importance should decay
    decayed = calculate_importance(
        surprise=1.0,
        retrieval_count=0,
        age_hours=24.0,
        salience=0.5,
        dopamine=0.5
    )
    assert decayed < base
    
    # High Salience + Dopamine should decay slower
    slow_decay = calculate_importance(
        surprise=1.0,
        retrieval_count=0,
        age_hours=24.0,
        salience=1.0,
        dopamine=1.0
    )
    assert slow_decay > decayed

def test_reconsolidation():
    initial = calculate_importance(
        surprise=1.0,
        retrieval_count=0,
        age_hours=10.0
    )
    
    reconsolidated = calculate_importance(
        surprise=1.0,
        retrieval_count=5,
        age_hours=10.0
    )
    
    assert reconsolidated > initial
