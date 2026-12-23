import argparse
import json
import subprocess
from pathlib import Path


def build_trtexec_command(
    onnx_path,
    engine_path,
    trtexec="/usr/src/tensorrt/bin/trtexec",
    fp16=False,
):
    command = [
        str(trtexec),
        f"--onnx={Path(onnx_path)}",
        f"--saveEngine={Path(engine_path)}",
    ]
    command.append("--fp16" if fp16 else "--noTF32")
    return command


def build_engine(
    onnx_path,
    output,
    trtexec="/usr/src/tensorrt/bin/trtexec",
    fp16=False,
    dry_run=False,
    runner=subprocess.run,
):
    onnx_path = Path(onnx_path)
    output = Path(output)
    if not onnx_path.is_file():
        raise FileNotFoundError(onnx_path)
    if output.exists():
        raise FileExistsError(output)
    if output.suffix.lower() != ".engine":
        raise ValueError("TensorRT output must be an .engine file")

    command = build_trtexec_command(
        onnx_path, output, trtexec=trtexec, fp16=fp16
    )
    if dry_run:
        return {"command": command, "output": str(output), "fp16": fp16}

    output.parent.mkdir(parents=True, exist_ok=True)
    runner(command, check=True)
    if not output.is_file():
        raise RuntimeError("trtexec completed without creating the engine")
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Build a new TensorRT engine without overwriting files."
    )
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--trtexec", default="/usr/src/tensorrt/bin/trtexec"
    )
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None, runner=subprocess.run):
    args = parse_args(argv)
    result = build_engine(
        onnx_path=args.onnx,
        output=args.output,
        trtexec=args.trtexec,
        fp16=args.fp16,
        dry_run=args.dry_run,
        runner=runner,
    )
    if args.dry_run:
        print(json.dumps(result, indent=2))
        return result
    print(f"TensorRT engine saved: {result}")
    return result


if __name__ == "__main__":
    main()
