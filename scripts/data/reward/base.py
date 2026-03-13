"""
Base reward calculator interface for SpaceGen.

This module defines the abstract base class that all reward calculators
should inherit from, ensuring a consistent interface across different
reward types.
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import List, Union, Dict, Any
import logging

logger = logging.getLogger(__name__)


class BaseReward(ABC):
    """
    Abstract base class for reward calculators.

    All reward calculators should inherit from this class and implement
    the calculate method. This ensures consistent interface and behavior
    across different types of reward calculations.
    """

    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize the reward calculator.

        Args:
            config: Configuration dictionary for the reward calculator
        """
        self.config = config or {}
        self.name = self.__class__.__name__

    @abstractmethod
    def calculate(self, smiles_list: List[str]) -> np.ndarray:
        """
        Calculate reward scores for a list of SMILES strings.

        Args:
            smiles_list: List of SMILES strings to evaluate

        Returns:
            numpy array of reward scores
        """
        pass

    def __call__(self, smiles_list: List[str]) -> np.ndarray:
        """
        Make the reward calculator callable.

        Args:
            smiles_list: List of SMILES strings to evaluate

        Returns:
            numpy array of reward scores
        """
        return self.calculate(smiles_list)

    def validate_smiles(self, smiles: str) -> bool:
        """
        Validate if a SMILES string is chemically valid.

        Args:
            smiles: SMILES string to validate

        Returns:
            True if valid, False otherwise
        """
        try:
            from rdkit import Chem
            mol = Chem.MolFromSmiles(smiles)
            return mol is not None
        except Exception as e:
            logger.warning(f"Error validating SMILES '{smiles}': {e}")
            return False

    def filter_valid_smiles(self, smiles_list: List[str]) -> tuple:
        """
        Filter valid SMILES strings and return both valid list and validity mask.

        Args:
            smiles_list: List of SMILES strings to filter

        Returns:
            tuple of (valid_smiles_list, validity_mask_array)
        """
        valid_smiles = []
        validity_mask = []

        for smi in smiles_list:
            is_valid = self.validate_smiles(smi)
            validity_mask.append(is_valid)
            if is_valid:
                valid_smiles.append(smi)

        return valid_smiles, np.array(validity_mask)

    def handle_invalid_smiles(self, rewards: np.ndarray,
                            validity_mask: np.ndarray,
                            invalid_value: float = -10.0) -> np.ndarray:
        """
        Handle invalid SMILES by assigning penalty values.

        Args:
            rewards: Reward array for valid SMILES
            validity_mask: Boolean mask of SMILES validity
            invalid_value: Penalty value for invalid SMILES

        Returns:
            Complete reward array with penalties for invalid SMILES
        """
        full_rewards = np.full(len(validity_mask), invalid_value)
        full_rewards[validity_mask] = rewards
        return full_rewards

    def normalize_rewards(self, rewards: np.ndarray,
                         method: str = 'minmax',
                         target_range: tuple = (0, 1)) -> np.ndarray:
        """
        Normalize reward scores to a specified range.

        Args:
            rewards: Input reward array
            method: Normalization method ('minmax', 'zscore', 'none')
            target_range: Target range for minmax normalization

        Returns:
            Normalized reward array
        """
        if method == 'none':
            return rewards

        if len(rewards) == 0:
            return rewards

        if method == 'minmax':
            min_val, max_val = np.min(rewards), np.max(rewards)
            if max_val > min_val:
                normalized = (rewards - min_val) / (max_val - min_val)
                # Scale to target range
                normalized = normalized * (target_range[1] - target_range[0]) + target_range[0]
                return normalized
            else:
                # All values are the same
                return np.full_like(rewards, target_range[0])

        elif method == 'zscore':
            mean_val, std_val = np.mean(rewards), np.std(rewards)
            if std_val > 0:
                return (rewards - mean_val) / std_val
            else:
                return np.zeros_like(rewards)
        else:
            raise ValueError(f"Unknown normalization method: {method}")