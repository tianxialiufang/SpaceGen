"""
SpaceGen Reward Module

This module provides a comprehensive multi-objective reward calculation system
for molecular generation and optimization in drug discovery.

Supported reward types:
- Docking scores (QVina)
- Synthetic accessibility (SA Score)
- Drug-likeness (QED, Lipinski)
- Molecular similarity
- Custom property-based rewards
"""

from .base import BaseReward
from .docking import DockingReward
from .properties import SAReward, QEDReward, DruglikenessReward
from .similarity import SimilarityReward
from .multi_objective import MultiObjectiveReward

__all__ = [
    'BaseReward',
    'DockingReward',
    'SAReward',
    'QEDReward',
    'DruglikenessReward',
    'SimilarityReward',
    'MultiObjectiveReward'
]