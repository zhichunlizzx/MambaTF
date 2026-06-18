import argparse
import csv
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from mambatf.config import LABEL_MANIFEST, SEQ_SOURCES, TARGET_LIST


def main():
    parser = argparse.ArgumentParser(description="Export MambaTF manifest tables.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for TSV outputs.")
    args = parser.parse_args()
    out_dir = args.out_dir
    seq_path = out_dir / "seq_sources.tsv"
    tf_path = out_dir / "celltype_atac_tf_manifest.tsv"
    out_dir.mkdir(parents=True, exist_ok=True)

    with seq_path.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["seq_id", "cell_type", "atac_bw", "peak_bed"])
        for source in SEQ_SOURCES:
            writer.writerow([
                source["seq_id"],
                source["cell_type"],
                source["atac_bw"],
                source["peak_bed"] or "",
            ])

    with tf_path.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow([
            "seq_id", "cell_type", "tf", "label_bw", "use_for_loss"
        ])
        for source in SEQ_SOURCES:
            seq_id = source["seq_id"]
            cell_type = source["cell_type"]
            label_entry = LABEL_MANIFEST[seq_id]
            for tf, label_bw, use_for_loss in zip(
                TARGET_LIST,
                label_entry["label_files"],
                label_entry["label_mask"],
            ):
                writer.writerow([
                    seq_id,
                    cell_type,
                    tf,
                    label_bw or "",
                    int(use_for_loss),
                ])

    print(seq_path)
    print(tf_path)


if __name__ == "__main__":
    main()
