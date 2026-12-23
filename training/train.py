import argparse
import hashlib
import json
from pathlib import Path

from training.evaluate import write_json_new


def train_model(
    model_path,
    data,
    run_dir,
    epochs=30,
    patience=10,
    batch=8,
    imgsz=640,
    fraction=0.1,
    device="0",
    workers=0,
    optimizer="AdamW",
    lr0=0.00005,
    weight_decay=0.0005,
    warmup_epochs=1,
    close_mosaic=5,
    seed=42,
    save_period=5,
    dry_run=False,
    yolo_factory=None,
):
    model_path = Path(model_path)
    run_dir = Path(run_dir)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    if run_dir.exists():
        raise FileExistsError(run_dir)
    resolved_run_dir = run_dir.resolve()

    config = {
        "data": str(data),
        "epochs": epochs,
        "patience": patience,
        "batch": batch,
        "imgsz": imgsz,
        "fraction": fraction,
        "device": device,
        "workers": workers,
        "optimizer": optimizer,
        "lr0": lr0,
        "weight_decay": weight_decay,
        "warmup_epochs": warmup_epochs,
        "close_mosaic": close_mosaic,
        "seed": seed,
        "deterministic": True,
        "amp": True,
        "save_period": save_period,
        "project": str(resolved_run_dir.parent),
        "name": resolved_run_dir.name,
        "exist_ok": False,
    }
    source_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    result = {
        "source_model": str(model_path),
        "source_sha256": source_sha256,
        "run_dir": resolved_run_dir,
        "config": config,
    }
    if dry_run:
        return result

    if yolo_factory is None:
        from ultralytics import YOLO
        yolo_factory = YOLO

    model = yolo_factory(str(model_path))
    results = model.train(**config)
    manifest_path = resolved_run_dir / "manifest.json"
    payload = {
        "schema_version": 1,
        "source_model": {
            "path": str(model_path),
            "sha256": source_sha256,
        },
        "config": config,
        "results": str(results),
    }
    result["manifest"] = write_json_new(manifest_path, payload)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train YOLO into a new directory without overwriting runs."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default="configs/coco_local.yaml")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--lr0", type=float, default=0.00005)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--close-mosaic", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-period", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None, yolo_factory=None):
    args = parse_args(argv)
    result = train_model(
        model_path=args.model,
        data=args.data,
        run_dir=args.run_dir,
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        imgsz=args.imgsz,
        fraction=args.fraction,
        device=args.device,
        workers=args.workers,
        optimizer=args.optimizer,
        lr0=args.lr0,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        close_mosaic=args.close_mosaic,
        seed=args.seed,
        save_period=args.save_period,
        dry_run=args.dry_run,
        yolo_factory=yolo_factory,
    )
    if args.dry_run:
        result["run_dir"] = str(result["run_dir"])
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"Training manifest saved: {result['manifest']}")
    return result


if __name__ == "__main__":
    main()
