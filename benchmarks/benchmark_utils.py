import numpy as np


def summarize_latencies(latencies):
    values = np.asarray(latencies, dtype=np.float64)
    if values.size == 0:
        raise ValueError("At least one latency sample is required")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Latency samples must be finite and positive")
    mean = float(values.mean())
    return {
        "count": int(values.size),
        "mean_ms": mean,
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
        "fps": 1000.0 / mean,
    }


def benchmark_detector(detector, image, warmup=20, iterations=100):
    if warmup < 0 or iterations <= 0:
        raise ValueError("warmup must be >= 0 and iterations must be > 0")
    infer = detector if callable(detector) else detector.infer
    for _ in range(warmup):
        infer(image)

    timings = []
    for _ in range(iterations):
        _, timing = infer(image)
        timings.append(timing)

    component_mean = {}
    for key in ["preprocess_ms", "inference_ms", "postprocess_ms"]:
        component_mean[key] = float(np.mean([item[key] for item in timings]))
    return {
        "total_ms": summarize_latencies(
            [item["total_ms"] for item in timings]
        ),
        "component_mean_ms": component_mean,
    }
