#!/usr/bin/env python
"""Run MambaTF prediction and export BigWig tracks."""

from __future__ import annotations

import argparse
import subprocess
from operator import itemgetter
from pathlib import Path
import sys

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from mambatf.config import TARGET_LIST, build_sequence_data_file
from mambatf.data import RD_dataloader
from mambatf.models import MambaTFModel
from mambatf.training.config import load_predict_config
from mambatf.utils.genome import fai_2_choromosome_size


def write_predicted_result(
    results: dict,
    out_path: Path,
    chr_length: dict,
    target_list: list[str],
    reference_genome_idx: str,
    seq_length: int = 114688,
    window_size: int = 128,
) -> None:
    target_length = seq_length // window_size

    for target_name in target_list:
        bedgraph_path = out_path / f"{target_name}.bedgraph"
        if bedgraph_path.exists():
            bedgraph_path.unlink()

    for chrom, chr_result in results.items():
        chr_result = sorted(chr_result, key=itemgetter("start"))
        for target_idx, target_name in enumerate(target_list):
            with (out_path / f"{target_name}.bedgraph").open("a", encoding="utf-8") as handle:
                if chr_result[0]["start"] > 0:
                    handle.write(f"{chrom}\t0\t{chr_result[0]['start']}\t0\n")

                last_end = 0
                for item in chr_result:
                    if item["start"] >= last_end:
                        for bin_idx in range(target_length):
                            start = item["start"] + bin_idx * window_size
                            end = start + window_size
                            handle.write(f"{chrom}\t{start}\t{end}\t{item['predicted'][bin_idx][target_idx]}\n")
                    else:
                        gap_h = (last_end - item["start"]) // window_size
                        overlap_end = item["start"] + window_size * (gap_h + 1)
                        handle.write(f"{chrom}\t{last_end}\t{overlap_end}\t{item['predicted'][gap_h][target_idx]}\n")
                        for bin_idx in range(gap_h + 1, target_length):
                            start = item["start"] + bin_idx * window_size
                            end = start + window_size
                            handle.write(f"{chrom}\t{start}\t{end}\t{item['predicted'][bin_idx][target_idx]}\n")
                    last_end = item["end"]

                if chr_result[-1]["end"] < chr_length[chrom][0][-1]:
                    handle.write(f"{chrom}\t{chr_result[-1]['end']}\t{chr_length[chrom][0][-1]}\t0\n")

    for target_name in target_list:
        bed_path = out_path / f"{target_name}.bedgraph"
        sorted_path = out_path / f"{target_name}_sorted.bedgraph"
        bw_path = out_path / f"{target_name}.bw"

        subprocess.run(f"sort-bed {bed_path} > {sorted_path}", shell=True, check=True)
        subprocess.run(["bedGraphToBigWig", str(sorted_path), reference_genome_idx, str(bw_path)], check=True)
        bed_path.unlink(missing_ok=True)
        sorted_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict BigWig tracks with MambaTF.")
    parser.add_argument("--config", required=True, help="Path to a JSON config file.")
    args = parser.parse_args()

    config = load_predict_config(args.config)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(config.device)
    samples = np.loadtxt(config.samples, dtype=str, delimiter="\t")
    chr_length = fai_2_choromosome_size(config.reference_genome_fai)

    dataset = RD_dataloader(
        samples,
        config.reference_genome_file,
        config.sequence_data_file or build_sequence_data_file(),
        target_sequencing_file=None,
        window_width=config.window_width,
        extend=40960,
        nan=0,
        rc=False,
        test=True,
    )
    loader = torch.utils.data.DataLoader(dataset=dataset, batch_size=config.batch_size, shuffle=False)

    model = MambaTFModel(
        channels=config.model.channels,
        num_heads=config.model.num_heads,
        num_transformer_layers=config.model.num_transformer_layers,
        pooling_type=config.model.pooling_type,
        output_channels=len(TARGET_LIST),
        target_length=config.model.target_length,
        device=device,
    ).to(device)

    checkpoint = torch.load(config.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    results: dict[str, list[dict]] = {}
    with torch.no_grad():
        offset = 0
        for dna, seq, seq_id in tqdm(loader, ascii=True, desc="predict"):
            dna = dna.to(device)
            seq = seq.to(device)
            predicted = model(dna, seq).cpu().numpy()
            batch_size = predicted.shape[0]
            batch_samples = samples[offset:offset + batch_size]
            offset += batch_size
            for sample_row, pred_row, sample_seq_id in zip(batch_samples, predicted, seq_id.numpy()):
                chrom, start, end = sample_row[0], int(sample_row[1]), int(sample_row[2])
                results.setdefault(chrom, []).append(
                    {
                        "start": start,
                        "end": end,
                        "seq_id": int(sample_seq_id),
                        "predicted": pred_row,
                    }
                )

    write_predicted_result(
        results=results,
        out_path=output_dir,
        chr_length=chr_length,
        target_list=TARGET_LIST,
        reference_genome_idx=config.reference_genome_fai,
        window_size=config.window_width,
    )


if __name__ == "__main__":
    main()
