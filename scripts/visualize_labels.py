
from pathlib import Path
import random

import cv2
from ultralytics.data.utils import check_det_dataset

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = check_det_dataset(
        "coco128.yaml",
        autodownload=False
    )

    dataset = Path(data["path"])
    image_dir = dataset / "images" / "train2017"
    label_dir = dataset / "labels" / "train2017"

    images = sorted(image_dir.glob("*.jpg"))

    if not images:
        raise RuntimeError("No images found")

    random.seed(42)
    image_path = random.choice(images)

    label_path = label_dir / f"{image_path.stem}.txt"

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError("Failed to read image")

    height, width = image.shape[:2]

    if label_path.exists():
        for line in label_path.read_text().splitlines():

            parts = line.split()

            if len(parts) != 5:
                continue

            class_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])

            x1 = int((cx - bw / 2) * width)
            y1 = int((cy - bh / 2) * height)
            x2 = int((cx + bw / 2) * width)
            y2 = int((cy + bh / 2) * height)

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width - 1, x2)
            y2 = min(height - 1, y2)

            name = data["names"][class_id]

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                image,
                name,
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

    output_dir = ROOT / "assets"
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / "annotation_sample.jpg"
    cv2.imwrite(str(output_path), image)

    print(f"Saved: {output_path}")

    cv2.imshow("Ground Truth Annotations", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
