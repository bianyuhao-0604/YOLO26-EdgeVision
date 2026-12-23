import argparse
import hashlib
import json
import platform
from importlib import metadata
from pathlib import Path


def package_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def write_json_new(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return path


def extract_metrics(results):
    box = results.box
    names = results.names
    if isinstance(names, list):
        names = dict(enumerate(names))

    per_class = {
        names[index]: float(value)
        for index, value in enumerate(box.maps)
        if index in names
    }
    metrics = {
        "mAP50-95": float(box.map),
        "mAP50": float(box.map50),
        "mAP75": float(box.map75),
        "precision": float(box.mp) if box.mp is not None else None,
        "recall": float(box.mr) if box.mr is not None else None,
        "per_class_mAP50-95": per_class,
    }
    area_ap = getattr(results, "area_ap", {})
    for area in ["small", "medium", "large"]:
        key = f"metrics/mAP_{area}(B)"
        if key in area_ap:
            metrics[f"AP {area}"] = float(area_ap[key])
    return metrics


def evaluate_model(
    model_path,
    data,
    output,
    imgsz=640,
    batch=8,
    device="cpu",
    split="val",
    conf=None,
    iou=None,
    save_json=False,
    yolo_factory=None,
):
    model_path = Path(model_path)
    output = Path(output)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    model_format = model_path.suffix.lower().lstrip(".")
    if model_format not in {"pt", "onnx"}:
        raise ValueError("Model must be a .pt or .onnx file")
    if model_format == "onnx" and batch != 1:
        raise ValueError("Current fixed-shape ONNX models require batch=1")
    if output.suffix.lower() != ".json":
        raise ValueError("Evaluation report must be a .json file")

    run_dir = output.with_suffix("").resolve()
    if output.exists():
        raise FileExistsError(output)
    if run_dir.exists():
        raise FileExistsError(run_dir)
    output.parent.mkdir(parents=True, exist_ok=True)

    if yolo_factory is None:
        from ultralytics import YOLO
        yolo_factory = YOLO

    model = yolo_factory(str(model_path))
    val_args = {
        "data": str(data),
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "split": split,
        "project": str(run_dir.parent),
        "name": run_dir.name,
        "exist_ok": False,
        "save_json": save_json,
        "plots": True,
    }
    if conf is not None:
        val_args["conf"] = conf
    if iou is not None:
        val_args["iou"] = iou

    results = model.val(**val_args)
    metrics = extract_metrics(results)
    not_reported = [
        label for label in ["AP small", "AP medium", "AP large"]
        if label not in metrics
    ]
    sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    payload = {
        "schema_version": 1,
        "model": {
            "path": str(model_path),
            "format": model_format,
            "sha256": sha256,
        },
        "dataset": str(data),
        "evaluation": {
            "imgsz": imgsz,
            "batch": batch,
            "device": device,
            "split": split,
            "conf": conf,
            "iou": iou,
            "save_json": save_json,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "ultralytics": package_version("ultralytics"),
            "torch": package_version("torch"),
        },
        "artifacts": {"run_dir": str(run_dir)},
        "metrics": metrics,
        "not_reported": not_reported,
    }
    return write_json_new(output, payload)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate a PT or ONNX detector through Ultralytics val."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default="configs/coco_local.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", default="val")
    parser.add_argument("--conf", type=float)
    parser.add_argument("--iou", type=float)
    parser.add_argument("--save-json", action="store_true")
    return parser.parse_args(argv)


def main(argv=None, yolo_factory=None):
    args = parse_args(argv)
    output = evaluate_model(
        model_path=args.model,
        data=args.data,
        output=args.output,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        split=args.split,
        conf=args.conf,
        iou=args.iou,
        save_json=args.save_json,
        yolo_factory=yolo_factory,
    )
    print(f"Evaluation report saved: {output}")
    return output


if __name__ == "__main__":
    main()
