"""Build features and indexed TCN datasets for every raw daily parquet in a folder.

Usage:
    python -m cryptolab.microstructure.runner --raw_input data/raw_merged/BTCUSDT
"""

import argparse
import glob
import logging
import os
import shutil

from cryptolab.microstructure import dataset, feature

logging.basicConfig(level=logging.INFO, format="[pipeline] %(message)s")
logger = logging.getLogger(__name__)


def reset_folders(*folders: str) -> None:
    for folder in folders:
        if os.path.exists(folder):
            logger.info("Removing %s", folder)
            shutil.rmtree(folder)
        os.makedirs(folder, exist_ok=True)


def build_features(raw_folder: str, features_out: str) -> list[str]:
    """Run the feature builder on every raw parquet; return the compact feature files."""
    raw_files = sorted(glob.glob(os.path.join(raw_folder, "**/*.parquet"), recursive=True))
    if not raw_files:
        logger.error("No raw parquet files under %s", raw_folder)
        return []

    outputs = []
    for i, path in enumerate(raw_files, 1):
        logger.info("Features %d/%d: %s", i, len(raw_files), os.path.basename(path))
        try:
            outputs.append(
                feature.process_file(path, features_out, top_k=20, seq_windows=(5, 10, 20))
            )
        except Exception:
            logger.exception("Feature step failed for %s", path)
    return outputs


def build_datasets(feature_files: list[str], dataset_out: str, seq_len: int) -> None:
    for i, path in enumerate(feature_files, 1):
        logger.info("Dataset %d/%d: %s", i, len(feature_files), os.path.basename(path))
        try:
            dataset.build_dataset_for_day(path, seq_len=seq_len, out_root=dataset_out)
        except Exception:
            logger.exception("Dataset step failed for %s", path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw_input", default="data/raw_merged/BTCUSDT")
    parser.add_argument("--features_out", default="data/features/BTCUSDT")
    parser.add_argument("--dataset_out", default="datasets_tcn")
    parser.add_argument("--seq_len", type=int, default=160)
    parser.add_argument("--clean", action="store_true", help="Delete output folders first")
    args = parser.parse_args()

    if args.clean:
        reset_folders(args.features_out, args.dataset_out)
    else:
        os.makedirs(args.features_out, exist_ok=True)
        os.makedirs(args.dataset_out, exist_ok=True)

    feature_files = build_features(args.raw_input, args.features_out)
    if not feature_files:
        pattern = os.path.join(args.features_out, "*_compact_*.parquet")
        feature_files = sorted(glob.glob(pattern))
        logger.info("No new feature files; using %d existing ones", len(feature_files))

    build_datasets(feature_files, args.dataset_out, args.seq_len)


if __name__ == "__main__":
    main()
