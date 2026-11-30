"""Elastic Weight Consolidation (EWC) strategy for continual learning."""
import copy
from typing import Dict, Optional

import numpy as np
import torch

from nccf.continual import Model
from nccf.continual import (
    ConceptAgnosticStrategy,
    ConceptIncrementalStrategy,
)


class EWCStrategy(ConceptIncrementalStrategy, ConceptAgnosticStrategy):
    """
    Elastic Weight Consolidation strategy using Fisher Information Matrix.
    
    Prevents catastrophic forgetting by computing the importance of each weight
    after training on a task (using Fisher Information), then penalizing changes
    to important weights during future training.
    
    The loss is augmented with a penalty:
        Loss = L_new + (λ/2) Σ F_i(θ_i - θ*_i)²
    
    Where:
        - F_i: Fisher Information (importance) of parameter i
        - θ_i: Current parameter value
        - θ*_i: Parameter value after previous task
        - λ: Regularization strength
    
    Parameters
    ----------
    model : Model
        The continual learning model (must support EWC)
    ewc_lambda : float, optional
        Regularization strength (default: 1000.0)
        Higher values = stronger protection of old knowledge
    mode : str, optional
        'separate' to keep penalty for each task (default)
        'online' to consolidate with decay factor (not yet implemented)
    decay_factor : float, optional
        Decay for online mode (default: 0.9, not used in separate mode)
    keep_importance_data : bool, optional
        Whether to keep all importance data (default: True for separate mode)
    """
    
    def __init__(
        self,
        model: Model,
        ewc_lambda: float = 1000.0,
        mode: str = "separate",
        decay_factor: float = 0.9,
        keep_importance_data: bool = True
    ):
        self._model = model
        self._ewc_lambda = ewc_lambda
        self._mode = mode
        self._decay_factor = decay_factor
        self._keep_importance_data = keep_importance_data
        
        # Storage for parameters and importances from each task
        self._saved_params: Dict[int, Dict[str, torch.Tensor]] = {}
        self._importances: Dict[int, Dict[str, torch.Tensor]] = {}
        self._task_count = 0
        
        if mode not in ['separate', 'online']:
            raise ValueError(f"Invalid mode: {mode}. Must be 'separate' or 'online'")
        
        if mode == 'online':
            raise NotImplementedError("Online mode not yet implemented. Use 'separate' mode.")
    
    def learn(self, data: np.ndarray, *args, **kwargs) -> None:
        """
        Learn from new data using EWC regularization if not the first task.
        
        Parameters
        ----------
        data : np.ndarray
            Training data for the current task/window
        """
        # Train with EWC penalty if not first task
        if self._task_count > 0:
            self._model.fit(
                data,
                ewc_params=self._saved_params,
                ewc_importances=self._importances,
                ewc_lambda=self._ewc_lambda,
                ewc_mode=self._mode
            )
        else:
            # First task: train normally
            self._model.fit(data)
        
        # Compute Fisher Information for this task
        importances = self._model.compute_fisher_information(data)
        
        # Store importances for this task
        self._importances[self._task_count] = importances
        
        # Save current parameters for this task
        self._saved_params[self._task_count] = self._get_current_params()
        
        self._task_count += 1
    
    def predict(self, data: np.ndarray, *args, **kwargs) -> tuple:
        """
        Predict anomalies using the current model.
        
        Parameters
        ----------
        data : np.ndarray
            Data to predict on
            
        Returns
        -------
        tuple
            (predicted labels, anomaly scores)
        """
        return self._model.predict(data)
    
    def name(self) -> str:
        """Return strategy name."""
        return "EWC"
    
    def additional_info(self) -> Dict:
        """Return additional strategy information."""
        total_params = sum(
            sum(p.numel() for p in task_params.values())
            for task_params in self._saved_params.values()
        )
        total_importances = sum(
            sum(imp.numel() for imp in task_imps.values())
            for task_imps in self._importances.values()
        )
        
        return {
            "model": self._model.name(),
            "ewc_lambda": self._ewc_lambda,
            "mode": self._mode,
            "task_count": self._task_count,
            "num_saved_tasks": len(self._saved_params),
            "total_stored_params": total_params,
            "total_stored_importances": total_importances,
            "memory_efficient": self._mode == 'online'
        }
    
    def _get_current_params(self) -> Dict[str, torch.Tensor]:
        """
        Get current model parameters as a dictionary.
        
        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary mapping parameter names to cloned tensors
        """
        params = {}
        if hasattr(self._model, 'model'):
            for name, param in self._model.model.named_parameters():
                params[name] = param.data.clone()
        return params
