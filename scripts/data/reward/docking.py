"""
Docking-based reward calculator for SpaceGen.

This module implements molecular docking reward calculation using QVina
to evaluate the binding affinity of generated molecules to target proteins.
"""

import numpy as np
from typing import List, Dict, Any
import logging

from .base import BaseReward

logger = logging.getLogger(__name__)


class DockingReward(BaseReward):
    """
    Docking reward calculator using QVina for molecular binding affinity prediction.

    This calculator uses molecular docking to predict the binding affinity
    of molecules to a target protein. Lower binding energies indicate
    stronger binding and therefore higher rewards.
    """

    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize the docking reward calculator.

        Args:
            config: Configuration dictionary containing docking parameters
        """
        super().__init__(config)

        # Default docking parameters
        self.exhaustiveness = self.config.get('exhaustiveness', 4)
        self.num_modes = self.config.get('num_modes', 10)
        self.num_cpu_dock = self.config.get('num_cpu_dock', 20)
        self.timeout_dock = self.config.get('timeout_dock', 100)
        self.timeout_gen3d = self.config.get('timeout_gen3d', 30)
        self.receptor_file = self.config.get('receptor_file')
        self.work_dir = self.config.get('work_dir', './temp_docking')

        # Normalization parameters
        self.normalization_method = self.config.get('normalization', 'minmax')
        self.energy_range = self.config.get('energy_range', (-12.0, -5.0))  # kcal/mol
        self.invalid_penalty = self.config.get('invalid_penalty', 10.0)

        if not self.receptor_file:
            raise ValueError("receptor_file must be specified in config for docking reward")

        # Initialize the existing DockingVina predictor
        self._init_vina_predictor()

    def _init_vina_predictor(self):
        """Initialize the existing DockingVina predictor from the codebase."""
        try:
            import sys
            import os
            sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from dock import DockingVina

            self.vina_predictor = DockingVina()
            # Configure the predictor with our parameters
            self.vina_predictor.exhaustiveness = self.exhaustiveness
            self.vina_predictor.num_modes = self.num_modes
            self.vina_predictor.num_cpu_dock = self.num_cpu_dock
            self.vina_predictor.timeout_dock = self.timeout_dock
            self.vina_predictor.timeout_gen3d = self.timeout_gen3d

            logger.info(f"Initialized DockingVina predictor with receptor: {self.receptor_file}")

        except ImportError as e:
            logger.error(f"Failed to import DockingVina: {e}")
            raise

    def calculate(self, smiles_list: List[str]) -> np.ndarray:
        """
        Calculate docking rewards for a list of SMILES strings.

        Args:
            smiles_list: List of SMILES strings to evaluate

        Returns:
            numpy array of docking reward scores (higher is better)
        """
        if not smiles_list:
            return np.array([])

        # Filter valid SMILES
        valid_smiles, validity_mask = self.filter_valid_smiles(smiles_list)

        if len(valid_smiles) == 0:
            logger.warning("No valid SMILES found in the input list")
            return np.full(len(smiles_list), -self.invalid_penalty)

        try:
            # Calculate docking scores using existing DockingVina
            logger.info(f"Calculating docking scores for {len(valid_smiles)} molecules...")

            # Set receptor file for the predictor
            self.vina_predictor.receptor_file = self.receptor_file

            # Get docking scores (negative because lower binding energy is better)
            docking_scores = np.array(self.vina_predictor.predict(valid_smiles))

            # Convert to rewards (negative scores because we want to maximize)
            docking_rewards = -docking_scores

            # Normalize rewards
            if self.normalization_method != 'none':
                docking_rewards = self._normalize_docking_rewards(docking_rewards)

            # Handle invalid SMILES
            full_rewards = self.handle_invalid_smiles(
                docking_rewards, validity_mask, -self.invalid_penalty
            )

            logger.info(f"Docking calculation completed. Range: [{np.min(full_rewards):.3f}, {np.max(full_rewards):.3f}]")

            return full_rewards

        except Exception as e:
            logger.error(f"Error in docking calculation: {e}")
            return np.full(len(smiles_list), -self.invalid_penalty)

    def _normalize_docking_rewards(self, rewards: np.ndarray) -> np.ndarray:
        """
        Normalize docking scores using energy-based normalization.

        Args:
            rewards: Raw docking reward scores

        Returns:
            Normalized reward scores
        """
        if self.normalization_method == 'energy':
            # Energy-based normalization using configured range
            min_energy, max_energy = self.energy_range

            # Clamp values to reasonable range
            clamped_rewards = np.clip(rewards, min_energy, max_energy)

            # Normalize to [0, 1] where lower energy = higher reward
            normalized = (max_energy - clamped_rewards) / (max_energy - min_energy)
            return normalized

        else:
            # Use base class normalization
            return self.normalize_rewards(
                rewards, method=self.normalization_method, target_range=(0, 1)
            )

    def get_docking_details(self, smiles: str) -> Dict[str, Any]:
        """
        Get detailed docking information for a single molecule.

        Args:
            smiles: SMILES string to analyze

        Returns:
            Dictionary containing detailed docking information
        """
        if not self.validate_smiles(smiles):
            return {'error': 'Invalid SMILES'}

        try:
            # This would require extending the DockingVina class to return
            # more detailed information. For now, return basic info.
            score = self.vina_predictor.predict([smiles])[0]

            return {
                'smiles': smiles,
                'binding_energy': score,
                'reward_score': -score,
                'valid': True
            }
        except Exception as e:
            return {
                'smiles': smiles,
                'error': str(e),
                'valid': False
            }

    def set_receptor(self, receptor_file: str):
        """
        Update the receptor file for docking.

        Args:
            receptor_file: Path to the new receptor file
        """
        self.receptor_file = receptor_file
        self.config['receptor_file'] = receptor_file
        logger.info(f"Updated receptor file to: {receptor_file}")

    def __repr__(self):
        return (f"DockingReward(receptor='{self.receptor_file}', "
                f"exhaustiveness={self.exhaustiveness}, "
                f"normalization='{self.normalization_method}')")