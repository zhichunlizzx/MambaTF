"""Evaluation metrics for MambaTF."""

from typing import Optional

import torch
from einops import rearrange
from torchmetrics import Metric


class MeanPearsonCorrCoefPerChannel(Metric):
    """Mean Pearson correlation aggregated over regions for each output channel."""

    is_differentiable: Optional[bool] = False
    higher_is_better: Optional[bool] = True

    def __init__(self, n_channels: int, dist_sync_on_step: bool = False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.reduce_dims = (0, 1)
        self.add_state("product", default=torch.zeros(n_channels, dtype=torch.float32), dist_reduce_fx="sum")
        self.add_state("true", default=torch.zeros(n_channels, dtype=torch.float32), dist_reduce_fx="sum")
        self.add_state("true_squared", default=torch.zeros(n_channels, dtype=torch.float32), dist_reduce_fx="sum")
        self.add_state("pred", default=torch.zeros(n_channels, dtype=torch.float32), dist_reduce_fx="sum")
        self.add_state("pred_squared", default=torch.zeros(n_channels, dtype=torch.float32), dist_reduce_fx="sum")
        self.add_state("count", default=torch.zeros(n_channels, dtype=torch.float32), dist_reduce_fx="sum")

    def update(
        self,
        preds: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> None:
        assert preds.shape == target.shape
        if mask is None:
            mask = torch.ones_like(target)

        masked_preds = preds * mask
        masked_target = target * mask
        self.product += torch.sum(masked_preds * target, dim=self.reduce_dims)
        self.true += torch.sum(masked_target, dim=self.reduce_dims)
        self.true_squared += torch.sum(torch.square(target) * mask, dim=self.reduce_dims)
        self.pred += torch.sum(masked_preds, dim=self.reduce_dims)
        self.pred_squared += torch.sum(torch.square(preds) * mask, dim=self.reduce_dims)
        self.count += torch.sum(mask, dim=self.reduce_dims)

    def compute(self) -> torch.Tensor:
        safe_count = torch.clamp(self.count, min=1.0)
        true_mean = self.true / safe_count
        pred_mean = self.pred / safe_count

        covariance = (
            self.product
            - true_mean * self.pred
            - pred_mean * self.true
            + safe_count * true_mean * pred_mean
        )

        true_var = self.true_squared - safe_count * torch.square(true_mean)
        pred_var = self.pred_squared - safe_count * torch.square(pred_mean)
        tp_var = torch.sqrt(true_var) * torch.sqrt(pred_var)
        correlation = covariance / torch.clamp(tp_var, min=1e-8)
        return torch.where(self.count > 0, correlation, torch.zeros_like(correlation))


def convert_resolution(target: torch.Tensor, window_width: int, aim_resolution: int) -> torch.Tensor:
    """Average adjacent bins to match a lower-resolution target grid."""
    k = aim_resolution // window_width
    target = rearrange(target, "b (r n) d -> b r n d", n=k)
    return torch.mean(target, dim=2)
