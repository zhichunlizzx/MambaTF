"""Loss functions for MambaTF."""

import torch


def weighted_regression_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    target_mask: torch.Tensor,
    dynamic_weight: float = 2.0,
    max_scale: float = 5.0,
) -> torch.Tensor:
    """Emphasize higher-signal bins while preserving a continuous regression loss."""
    eps = 1e-4
    valid_counts = target_mask.sum(dim=(0, 1), keepdim=True).clamp_min(1.0)
    per_tf_mean = ((target.detach() * target_mask).sum(dim=(0, 1), keepdim=True) / valid_counts).clamp_min(eps)
    normalized_target = (target.detach() / per_tf_mean).clamp(max=max_scale)
    weights = 1.0 + dynamic_weight * normalized_target
    squared_error = torch.square(prediction - target) * weights * target_mask
    per_tf_loss = squared_error.sum(dim=(0, 1)) / target_mask.sum(dim=(0, 1)).clamp_min(1.0)
    valid_tf = (target_mask.sum(dim=(0, 1)) > 0).float()
    return (per_tf_loss * valid_tf).sum() / valid_tf.sum().clamp_min(1.0)
