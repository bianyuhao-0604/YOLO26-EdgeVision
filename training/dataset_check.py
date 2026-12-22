
import argparse
from collections import Counter
from pathlib import Path

from ultralytics.data.utils import check_det_dataset


def parse_args():
    parser = argparse.ArgumentParser(
        description="Check a YOLO detection dataset without downloading it."
    )
    parser.add_argument(
        "--data",
        default="coco128.yaml",
        help="Dataset YAML path or Ultralytics dataset name."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    data = check_det_dataset(
        args.data,
        autodownload=False
    )

    root = Path(data["path"])
    image_dir = root / "images" / "train2017"
    label_dir = root / "labels" / "train2017"

    images = sorted(image_dir.glob("*.jpg"))
    labels = sorted(label_dir.glob("*.txt"))

    names = data["names"]
    class_count = Counter()
    missing_labels = []
    invalid_labels = []

    for image in images:
        label = label_dir / f"{image.stem}.txt"

        if not label.exists():
            missing_labels.append(image.name)
            continue

        for line in label.read_text(
            encoding="utf-8"
        ).splitlines():

            parts = line.split()

            if not parts:
                continue

            try:
                if len(parts) != 5:
                    raise ValueError("Invalid field count")

                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:])

                if class_id not in names:
                    raise ValueError("Invalid class ID")

                if not all(
                    0 <= v <= 1 for v in (x, y, w, h)
                ):
                    raise ValueError("Invalid coordinates")

                if w <= 0 or h <= 0:
                    raise ValueError("Invalid box size")

                class_count[class_id] += 1

            except ValueError:
                invalid_labels.append(
                    (label.name, line)
                )

    print("=" * 50)
    print("DATASET INSPECTION REPORT")
    print("=" * 50)

    print(f"Dataset: {root}")
    print(f"Images: {len(images)}")
    print(f"Label files: {len(labels)}")
    print(f"Defined classes: {len(names)}")
    print(f"Present classes: {len(class_count)}")
    print(f"Total valid objects: {sum(class_count.values())}")
    print(f"Missing labels: {len(missing_labels)}")
    print(f"Invalid labels: {len(invalid_labels)}")

    print("\nClass distribution:")

    for class_id, count in class_count.most_common():
        print(f"{names[class_id]:20s} {count:5d}")

    if invalid_labels:
        print("\nInvalid label examples:")
        for item in invalid_labels[:10]:
            print(item)


if __name__ == "__main__":
    main()
