"""Configuration helpers for training and prediction scripts."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union


@dataclass
class ModelConfig:
    channels: int = 384
    num_heads: int = 8
    num_transformer_layers: int = 3
    pooling_type: str = "max"
    target_length: int = 7168


@dataclass
class RuntimeConfig:
    device: str = "cuda:0"
    data_parallel: bool = False
    num_workers: int = 0


@dataclass
class TrainingConfig:
    learning_rate: float = 1e-4
    batch_size: int = 4
    num_epochs: int = 500
    steps_per_epoch: int = 10000
    window_width: int = 16
    extend_bp: int = 40960
    max_grad_norm: float = 5.0
    dynamic_weight: float = 2.0
    max_scale: float = 5.0
    validation_resolution: int = 1024
    tensorboard: bool = True


@dataclass
class DataConfig:
    reference_genome_file: str = ""
    train_samples: str = ""
    validation_samples: str = ""
    sequence_data_file: list[list[list[str]]] = field(default_factory=list)


@dataclass
class TrainRunConfig:
    output_dir: str = "outputs/train"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


@dataclass
class PredictConfig:
    checkpoint_path: str = ""
    output_dir: str = "outputs/predict"
    reference_genome_file: str = ""
    reference_genome_fai: str = ""
    samples: str = ""
    sequence_data_file: list[list[list[str]]] = field(default_factory=list)
    device: str = "cuda:0"
    window_width: int = 16
    batch_size: int = 1
    model: ModelConfig = field(default_factory=ModelConfig)


def _load_json(path: Union[str, Path]) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_train_config(path: Union[str, Path]) -> TrainRunConfig:
    raw = _load_json(path)
    return TrainRunConfig(
        output_dir=raw.get("output_dir", "outputs/train"),
        data=DataConfig(**raw.get("data", {})),
        model=ModelConfig(**raw.get("model", {})),
        training=TrainingConfig(**raw.get("training", {})),
        runtime=RuntimeConfig(**raw.get("runtime", {})),
    )


def load_predict_config(path: Union[str, Path]) -> PredictConfig:
    raw = _load_json(path)
    return PredictConfig(
        checkpoint_path=raw.get("checkpoint_path", ""),
        output_dir=raw.get("output_dir", "outputs/predict"),
        reference_genome_file=raw.get("reference_genome_file", ""),
        reference_genome_fai=raw.get("reference_genome_fai", ""),
        samples=raw.get("samples", ""),
        sequence_data_file=raw.get("sequence_data_file", []),
        device=raw.get("device", "cuda:0"),
        window_width=raw.get("window_width", 16),
        batch_size=raw.get("batch_size", 1),
        model=ModelConfig(**raw.get("model", {})),
    )
