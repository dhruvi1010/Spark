"""Shared verification harness used by every paper's train_sanity.py and tests.py."""
import importlib.util
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn as nn


def load_paper_module(folder: Union[str, Path]):
    """Load `solution.py` when MODEL_IMPL=solution, otherwise `model.py`."""
    folder = Path(folder)
    impl = os.environ.get("MODEL_IMPL", "model").strip().lower()
    target = folder / ("solution.py" if impl == "solution" else "model.py")
    spec = importlib.util.spec_from_file_location(f"{folder.name}_{impl}", target)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {target}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def assert_shape_contract(
    module: nn.Module,
    dummy_input: Union[torch.Tensor, Tuple[Any, ...], Dict[str, Any]],
    expected_output_shape: Tuple[int, ...],
) -> torch.Tensor:
    """Run dummy_input through module and assert the output tensor shape matches."""
    if isinstance(dummy_input, dict):
        out = module(**dummy_input)
    elif isinstance(dummy_input, tuple):
        out = module(*dummy_input)
    else:
        out = module(dummy_input)

    if isinstance(out, tuple):
        out = out[0]
    assert isinstance(out, torch.Tensor), f"Expected Tensor output, got {type(out)}"
    assert tuple(out.shape) == tuple(expected_output_shape), (
        f"Shape mismatch: expected {tuple(expected_output_shape)}, got {tuple(out.shape)}"
    )
    return out


def audit_gradients(
    model: nn.Module,
    expected_frozen_names: Optional[Iterable[str]] = None,
) -> None:
    """Assert no NaN/Inf grads, trainable params got grads, and frozen params got none."""
    frozen_set = set(expected_frozen_names or [])
    for name, param in model.named_parameters():
        is_frozen = (not param.requires_grad) or any(f in name for f in frozen_set)
        if is_frozen:
            assert param.grad is None, f"Frozen parameter '{name}' unexpectedly received gradients"
            continue
        assert param.grad is not None, f"Trainable parameter '{name}' received no gradient (grad is None)"
        assert not torch.isnan(param.grad).any(), f"NaN detected in gradient of '{name}'"
        assert not torch.isinf(param.grad).any(), f"Inf detected in gradient of '{name}'"


def overfit_single_batch(
    model: nn.Module,
    batch: Any,
    loss_fn: Callable[[nn.Module, Any], torch.Tensor],
    steps: int = 200,
    lr: float = 1e-3,
    target_loss: float = 1e-2,
) -> List[float]:
    """Train on a single batch; assert final loss <= target_loss and return loss history."""
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr)
    history: List[float] = []

    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model, batch)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().cpu().item()))

    assert history[-1] <= target_loss, (
        f"Single-batch overfit failed: final loss {history[-1]:.6f} > target {target_loss:.6f}"
    )
    return history
