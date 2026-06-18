#!/usr/bin/env python
"""Train MambaTF from a JSON config."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from mambatf.config import LABEL_MANIFEST, TARGET_LIST, build_sequence_data_file
from mambatf.data import RD_dataloader
from mambatf.models import MambaTFModel
from mambatf.training import (
    MeanPearsonCorrCoefPerChannel,
    convert_resolution,
    weighted_regression_loss,
)
from mambatf.training.config import load_train_config
from mambatf.utils.genome import split_based_num


def lr_lambda(epoch: int) -> float:
    if epoch < 50:
        return 1.0
    if epoch < 70:
        return 0.5 ** (epoch - 50)
    return (0.5 ** 50) * (0.3 ** (epoch - 70))


def build_model(device: torch.device, output_channels: int, config) -> torch.nn.Module:
    model = MambaTFModel(
        channels=config.model.channels,
        num_heads=config.model.num_heads,
        num_transformer_layers=config.model.num_transformer_layers,
        pooling_type=config.model.pooling_type,
        output_channels=output_channels,
        target_length=config.model.target_length,
        device=device,
    ).to(device)
    if config.runtime.data_parallel and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    return model


def evaluate(model: torch.nn.Module, samples: np.ndarray, config, device: torch.device) -> tuple[float, torch.Tensor]:
    dataset = RD_dataloader(
        samples,
        config.data.reference_genome_file,
        config.data.sequence_data_file or build_sequence_data_file(),
        LABEL_MANIFEST,
        window_width=config.training.window_width,
        extend=config.training.extend_bp,
        nan=0,
        valid=True,
        rc=False,
    )
    loader = DataLoader(dataset=dataset, batch_size=1, shuffle=False, num_workers=config.runtime.num_workers)
    metric = MeanPearsonCorrCoefPerChannel(n_channels=len(TARGET_LIST))
    total_loss = 0.0

    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, ascii=True, desc="eval"):
            dna, seq, target, target_mask, _ = batch
            dna = dna.to(device)
            seq = seq.to(device)
            target = target.to(device)
            target_mask = target_mask.to(device)

            predicted = model(dna, seq)
            loss = weighted_regression_loss(
                predicted,
                target,
                target_mask,
                dynamic_weight=config.training.dynamic_weight,
                max_scale=config.training.max_scale,
            )
            total_loss += loss.item()

            target_res = convert_resolution(target, config.training.window_width, config.training.validation_resolution).cpu()
            pred_res = convert_resolution(predicted, config.training.window_width, config.training.validation_resolution).cpu()
            mask_res = convert_resolution(target_mask, config.training.window_width, config.training.validation_resolution).cpu()
            metric.update(target_res, pred_res, mask_res)

    return total_loss / max(len(loader), 1), metric.compute()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MambaTF.")
    parser.add_argument("--config", required=True, help="Path to a JSON config file.")
    args = parser.parse_args()

    config = load_train_config(args.config)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(config.runtime.device)
    train_samples = np.loadtxt(config.data.train_samples, dtype=str, delimiter="\t")
    validation_samples = np.loadtxt(config.data.validation_samples, dtype=str, delimiter="\t")

    model = build_model(device, len(TARGET_LIST), config)
    optimizer = torch.optim.Adam(model.parameters(), config.training.learning_rate)
    scheduler = LambdaLR(optimizer, lr_lambda)
    writer = SummaryWriter(log_dir=str(output_dir / "tensorboard")) if config.training.tensorboard else None

    best_pearson = float("-inf")
    for epoch in range(config.training.num_epochs):
        epoch_samples, _ = split_based_num(train_samples, config.training.steps_per_epoch)
        train_dataset = RD_dataloader(
            epoch_samples,
            config.data.reference_genome_file,
            config.data.sequence_data_file or build_sequence_data_file(),
            LABEL_MANIFEST,
            window_width=config.training.window_width,
            extend=config.training.extend_bp,
            nan=0,
            rc=False,
        )
        train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=config.training.batch_size,
            shuffle=True,
            num_workers=config.runtime.num_workers,
        )

        metric_train = MeanPearsonCorrCoefPerChannel(n_channels=len(TARGET_LIST))
        loss_train = 0.0
        model.train()
        for batch in tqdm(train_loader, ascii=True, desc=f"train epoch {epoch}"):
            dna, seq, target, target_mask, _ = batch
            dna = dna.to(device)
            seq = seq.to(device)
            target = target.to(device)
            target_mask = target_mask.to(device)

            optimizer.zero_grad()
            outputs = model(dna, seq)
            loss = weighted_regression_loss(
                outputs,
                target,
                target_mask,
                dynamic_weight=config.training.dynamic_weight,
                max_scale=config.training.max_scale,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.training.max_grad_norm)
            optimizer.step()

            loss_train += loss.item()
            metric_train.update(outputs.detach().cpu(), target.detach().cpu(), target_mask.detach().cpu())

        scheduler.step()
        train_pearson = metric_train.compute()
        eval_loss, eval_pearson = evaluate(model, validation_samples, config, device)
        avg_eval_pearson = float(eval_pearson.mean().item())

        if writer is not None:
            writer.add_scalar("train/loss", loss_train / max(len(train_loader), 1), epoch)
            writer.add_scalar("train/pearson_mean", train_pearson.mean().item(), epoch)
            writer.add_scalar("eval/loss", eval_loss, epoch)
            writer.add_scalar("eval/pearson_mean", avg_eval_pearson, epoch)

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "learning_rate": config.training.learning_rate,
        }
        torch.save(checkpoint, output_dir / "model.last.pth")
        if avg_eval_pearson > best_pearson:
            best_pearson = avg_eval_pearson
            torch.save(checkpoint, output_dir / "model.best.pth")

        print(
            f"epoch={epoch} "
            f"train_loss={loss_train / max(len(train_loader), 1):.6f} "
            f"eval_loss={eval_loss:.6f} "
            f"eval_pearson={avg_eval_pearson:.6f}"
        )

    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
