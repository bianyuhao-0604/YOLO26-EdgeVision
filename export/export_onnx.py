import argparse
import hashlib
import json
import platform
import shutil
import tempfile
from pathlib import Path

from training.evaluate import package_version, write_json_new


def copy_file_new(source, destination):
    source = Path(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src:
        with destination.open("xb") as dst:
            try:
                shutil.copyfileobj(src, dst)
            except Exception:
                destination.unlink()
                raise
    return destination


def export_onnx(
    model_path,
    output,
    imgsz=640,
    batch=1,
    opset=17,
    dry_run=False,
    yolo_factory=None,
):
    model_path = Path(model_path)
    output = Path(output)
    manifest = output.with_suffix(".manifest.json")
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    if model_path.suffix.lower() != ".pt":
        raise ValueError("ONNX export source must be a .pt file")
    if output.suffix.lower() != ".onnx":
        raise ValueError("Export output must be a .onnx file")
    if output.exists():
        raise FileExistsError(output)
    if manifest.exists():
        raise FileExistsError(manifest)

    config = {
        "format": "onnx",
        "imgsz": imgsz,
        "batch": batch,
        "dynamic": False,
        "simplify": True,
        "opset": opset,
        "nms": False,
    }
    result = {
        "source_model": str(model_path),
        "output": output,
        "config": config,
    }
    if dry_run:
        return result

    if yolo_factory is None:
        from ultralytics import YOLO
        yolo_factory = YOLO

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".onnx-export-", dir=output.parent
    ) as temporary:
        temporary_model = Path(temporary) / "candidate.pt"
        shutil.copyfile(model_path, temporary_model)
        model = yolo_factory(str(temporary_model))
        exported = Path(model.export(**config))
        copy_file_new(exported, output)

    source_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    output_sha256 = hashlib.sha256(output.read_bytes()).hexdigest()
    payload = {
        "schema_version": 1,
        "source_model": {
            "path": str(model_path),
            "sha256": source_sha256,
        },
        "output": {
            "path": str(output),
            "sha256": output_sha256,
        },
        "config": config,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "ultralytics": package_version("ultralytics"),
            "torch": package_version("torch"),
        },
    }
    result["manifest"] = write_json_new(manifest, payload)
    result["source_sha256"] = source_sha256
    result["output_sha256"] = output_sha256
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Export a copied PT model without overwriting artifacts."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None, yolo_factory=None):
    args = parse_args(argv)
    result = export_onnx(
        model_path=args.model,
        output=args.output,
        imgsz=args.imgsz,
        batch=args.batch,
        opset=args.opset,
        dry_run=args.dry_run,
        yolo_factory=yolo_factory,
    )
    if args.dry_run:
        result["output"] = str(result["output"])
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"ONNX model saved: {result['output']}")
        print(f"Export manifest saved: {result['manifest']}")
    return result


if __name__ == "__main__":
    main()
