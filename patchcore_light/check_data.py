from __future__ import annotations

import argparse
from pathlib import Path

from .data import list_categories, load_category


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a supported anomaly-detection dataset directory structure")
    parser.add_argument("--root", default="mvtec_anomaly_detection")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    categories = list_categories(root)
    if not categories:
        raise SystemExit(f"No supported dataset categories found under {root}")

    total_train = total_test = total_masks = 0
    print(f"Root: {root}")
    for category in categories:
        records = load_category(root, category)
        masks = sum(item.mask_path is not None for item in records.test if item.label == 1)
        anomalies = sum(item.label == 1 for item in records.test)
        total_train += len(records.train)
        total_test += len(records.test)
        total_masks += masks
        print(f"{category:12s} train={len(records.train):4d} test={len(records.test):4d} anomaly={anomalies:4d} masks={masks:4d}")
    print(f"Total categories={len(categories)} train={total_train} test={total_test} masks={total_masks}")


if __name__ == "__main__":
    main()
