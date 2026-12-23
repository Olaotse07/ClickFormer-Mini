"""CPU production telemetry benchmarker for ClickFormer-Mini (Offline AND 320 ms Streaming ONNX).

Measures:
- Total bundle disk size on disk (MB, including external `.weights` / `.data` mmap files)
- **Offline mode**: `5 s` and `15 s` clip p50/p95 ms, `RTF`, `PazaBench RTFx`, and Peak RSS RAM (MB)
- **Live Streaming mode**: `320 ms` (`5,120`-sample) chunk p50/p95 compute ms across a continuous
  multi-chunk simulated call, end-to-end algorithmic+compute latency, streaming `RTF` / `RTFx`,
  and Peak RSS RAM (MB)
- Supports `--disable-prepacking` toggle for ARM64 ORT 1.28.x KleidiAI RAM verification (`#4557`).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import psutil

from clickformer.export.tdt_ort import ClickFormerOfflineORT
from clickformer.export.tdt_stream_ort import ClickFormerStreamingORT


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def _file_with_external_size_mb(path: Path) -> float:
    total = path.stat().st_size if path.exists() else 0
    for suffix in (".data", ".weights"):
        ext = Path(f"{path}{suffix}")
        if ext.exists():
            total += ext.stat().st_size
    ext_stem = path.with_suffix(".weights")
    if ext_stem.exists() and ext_stem != path:
        total += ext_stem.stat().st_size
    return total / (1024 * 1024)


def benchmark_offline_bundle_cpu(
    encoder_path: str | Path,
    predictor_path: str | Path,
    joiner_path: str | Path,
    tokenizer_model_path: str | Path,
    *,
    durations_sec: tuple[float, ...] = (5.0, 15.0),
    num_warmup: int = 1,
    num_runs: int = 5,
    num_threads: int = 4,
    disable_prepacking: bool = False,
    sample_rate: int = 16000,
) -> dict[str, object]:
    """Benchmark the offline TDT ONNX bundle (`encoder_offline` + `predictor` + `joiner`) on CPU."""
    enc_p, pred_p, join_p = Path(encoder_path), Path(predictor_path), Path(joiner_path)
    bundle_mb = (
        _file_with_external_size_mb(enc_p)
        + _file_with_external_size_mb(pred_p)
        + _file_with_external_size_mb(join_p)
    )

    rss_before = _rss_mb()
    runner = ClickFormerOfflineORT(
        enc_p,
        pred_p,
        join_p,
        tokenizer_model_path,
        num_threads=num_threads,
        disable_prepacking=disable_prepacking,
    )
    peak_rss = max(rss_before, _rss_mb())
    rng = np.random.default_rng(42)
    per_duration: dict[str, dict[str, float]] = {}

    for dur in durations_sec:
        wav = rng.standard_normal(int(dur * sample_rate)).astype(np.float32) * 0.1
        for _ in range(num_warmup):
            runner.transcribe(wav)
            peak_rss = max(peak_rss, _rss_mb())

        lats: list[float] = []
        for _ in range(num_runs):
            t0 = time.perf_counter()
            runner.transcribe(wav)
            lats.append(time.perf_counter() - t0)
            peak_rss = max(peak_rss, _rss_mb())

        arr = np.array(lats, dtype=np.float64)
        mean_s = float(np.mean(arr))
        p50_s = float(np.percentile(arr, 50))
        p95_s = float(np.percentile(arr, 95))
        per_duration[f"{dur:g}s"] = {
            "mean_ms": round(mean_s * 1000.0, 2),
            "p50_ms": round(p50_s * 1000.0, 2),
            "p95_ms": round(p95_s * 1000.0, 2),
            "p50_rtf": round(p50_s / dur, 4),
            "p50_rtfx": round(dur / max(p50_s, 1e-9), 2),
        }

    return {
        "mode": "offline",
        "encoder_path": str(enc_p),
        "bundle_size_mb": round(bundle_mb, 2),
        "num_threads": num_threads,
        "disable_prepacking": disable_prepacking,
        "cpu_platform": platform.processor() or platform.machine(),
        "os": platform.platform(),
        "peak_rss_mb": round(peak_rss, 2),
        "rss_delta_mb": round(peak_rss - rss_before, 2),
        "benchmarks": per_duration,
    }


def benchmark_streaming_bundle_cpu(
    encoder_stream_path: str | Path,
    predictor_path: str | Path,
    joiner_path: str | Path,
    tokenizer_model_path: str | Path,
    *,
    num_warmup_chunks: int = 2,
    num_chunks: int = 20,
    num_threads: int = 4,
    disable_prepacking: bool = False,
    sample_rate: int = 16000,
) -> dict[str, object]:
    """Benchmark live 320 ms chunk-by-chunk CPU streaming latency, RTF, RTFx, and Peak RAM."""
    enc_p, pred_p, join_p = Path(encoder_stream_path), Path(predictor_path), Path(joiner_path)
    bundle_mb = (
        _file_with_external_size_mb(enc_p)
        + _file_with_external_size_mb(pred_p)
        + _file_with_external_size_mb(join_p)
    )

    rss_before = _rss_mb()
    runner = ClickFormerStreamingORT(
        enc_p,
        pred_p,
        join_p,
        tokenizer_model_path,
        num_threads=num_threads,
        disable_prepacking=disable_prepacking,
    )
    session = runner.new_session()
    chunk_samples = runner.chunk_samples
    chunk_sec = float(chunk_samples) / float(sample_rate)
    chunk_ms = chunk_sec * 1000.0

    peak_rss = max(rss_before, _rss_mb())
    rng = np.random.default_rng(123)

    for _ in range(num_warmup_chunks):
        session.push_chunk(rng.standard_normal(chunk_samples).astype(np.float32) * 0.1)
        peak_rss = max(peak_rss, _rss_mb())

    session.reset()
    chunk_lats: list[float] = []
    for _ in range(num_chunks):
        chunk = rng.standard_normal(chunk_samples).astype(np.float32) * 0.1
        t0 = time.perf_counter()
        session.push_chunk(chunk)
        chunk_lats.append(time.perf_counter() - t0)
        peak_rss = max(peak_rss, _rss_mb())

    arr = np.array(chunk_lats, dtype=np.float64)
    p50_s = float(np.percentile(arr, 50))
    p95_s = float(np.percentile(arr, 95))
    mean_s = float(np.mean(arr))

    return {
        "mode": "streaming",
        "encoder_path": str(enc_p),
        "bundle_size_mb": round(bundle_mb, 2),
        "chunk_ms": round(chunk_ms, 1),
        "num_chunks": num_chunks,
        "num_threads": num_threads,
        "disable_prepacking": disable_prepacking,
        "cpu_platform": platform.processor() or platform.machine(),
        "os": platform.platform(),
        "peak_rss_mb": round(peak_rss, 2),
        "rss_delta_mb": round(peak_rss - rss_before, 2),
        "chunk_mean_ms": round(mean_s * 1000.0, 2),
        "chunk_p50_ms": round(p50_s * 1000.0, 2),
        "chunk_p95_ms": round(p95_s * 1000.0, 2),
        "e2e_p50_latency_ms": round(chunk_ms + p50_s * 1000.0, 2),
        "streaming_p50_rtf": round(p50_s / chunk_sec, 4),
        "streaming_p50_rtfx": round(chunk_sec / max(p50_s, 1e-9), 2),
    }


def format_benchmark_markdown(
    offline_res: dict[str, object] | None = None,
    stream_res: dict[str, object] | None = None,
) -> str:
    """Format offline and/or live streaming CPU benchmarks as GitHub Markdown tables."""
    lines = ["## ClickFormer-Mini CPU Production Telemetry", ""]
    if offline_res is not None:
        benches: dict[str, dict[str, float]] = offline_res["benchmarks"]  # type: ignore[assignment]
        b5 = benches.get("5s", {})
        b15 = benches.get("15s", {})
        lines.extend(
            [
                "### Offline Mode",
                "| Bundle | Disk (MB) | Threads | Peak RSS (MB) | 5s p50 (ms) | 5s RTF | 5s RTFx | 15s p50 (ms) | 15s RTF |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                f"| `{Path(str(offline_res['encoder_path'])).name}` | {offline_res['bundle_size_mb']} | "
                f"{offline_res['num_threads']} | {offline_res['peak_rss_mb']} | "
                f"{b5.get('p50_ms', '—')} | {b5.get('p50_rtf', '—')} | {b5.get('p50_rtfx', '—')} | "
                f"{b15.get('p50_ms', '—')} | {b15.get('p50_rtf', '—')} |",
                "",
            ]
        )
    if stream_res is not None:
        lines.extend(
            [
                "### Live Streaming Mode",
                "| Bundle | Disk (MB) | Chunk (ms) | Compute p50 (ms) | Compute p95 (ms) | E2E Latency (ms) | RTF | RTFx | Peak RSS (MB) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                f"| `{Path(str(stream_res['encoder_path'])).name}` | {stream_res['bundle_size_mb']} | "
                f"{stream_res['chunk_ms']} | {stream_res['chunk_p50_ms']} | {stream_res['chunk_p95_ms']} | "
                f"{stream_res['e2e_p50_latency_ms']} | {stream_res['streaming_p50_rtf']} | "
                f"{stream_res['streaming_p50_rtfx']}x | {stream_res['peak_rss_mb']} |",
                "",
            ]
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark ClickFormer-Mini offline & streaming CPU ONNX.")
    parser.add_argument("--onnx-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--disable-prepacking", action="store_true")
    parser.add_argument("--offline-runs", type=int, default=5)
    parser.add_argument("--stream-chunks", type=int, default=20)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pred_p = args.onnx_dir / "predictor.onnx"
    join_p = args.onnx_dir / "joiner.onnx"
    off_p = args.onnx_dir / "encoder_offline.int8.onnx"
    str_p = args.onnx_dir / "encoder_stream.int8.onnx"

    offline_res = (
        benchmark_offline_bundle_cpu(
            off_p,
            pred_p,
            join_p,
            args.tokenizer,
            num_runs=args.offline_runs,
            num_threads=args.threads,
            disable_prepacking=args.disable_prepacking,
        )
        if off_p.exists()
        else None
    )
    stream_res = (
        benchmark_streaming_bundle_cpu(
            str_p,
            pred_p,
            join_p,
            args.tokenizer,
            num_chunks=args.stream_chunks,
            num_threads=args.threads,
            disable_prepacking=args.disable_prepacking,
        )
        if str_p.exists()
        else None
    )

    payload = {"offline": offline_res, "streaming": stream_res}
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(format_benchmark_markdown(offline_res, stream_res))


if __name__ == "__main__":
    main()
