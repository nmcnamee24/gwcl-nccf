from typing import Dict, Mapping, Optional, Iterable
import torch

def parameter_snapshot(module: torch.nn.Module, trainable_only: bool = False) -> Dict[str, torch.Tensor]:
    params = module.named_parameters()
    if trainable_only:
        params = ((name, parameter) for name, parameter in params if parameter.requires_grad)
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in params
    }

def parameter_delta(
    before: Mapping[str, torch.Tensor],
    module: torch.nn.Module,
    names: Optional[Iterable[str]] = None,
) -> Dict[str, float]:
    selected = set(names) if names is not None else set(before)
    deltas: Dict[str, float] = {}
    current = dict(module.named_parameters())
    for name in selected:
        if name not in before or name not in current:
            continue
        delta = current[name].detach().cpu() - before[name]
        deltas[name] = float(torch.linalg.vector_norm(delta).item())
    return deltas

def gradient_norms(module: torch.nn.Module) -> Dict[str, float]:
    norms: Dict[str, float] = {}
    for name, parameter in module.named_parameters():
        if parameter.grad is not None:
            norms[name] = float(torch.linalg.vector_norm(parameter.grad.detach()).item())
    return norms
