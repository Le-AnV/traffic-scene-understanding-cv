"""Export a trained semantic segmentation PyTorch checkpoint to ONNX and verify parity."""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from traffic_scene.core.config import resolve_project_path, settings
from traffic_scene.core.runtime import (
    build_ort_session_options,
    configure_cpu_runtime,
    resolve_cpu_threads,
)
from traffic_scene.inference.segmentation.loader import load_segmentation_model

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ParityReport:
    """Numerical parity and CPU latency comparison between PyTorch and ONNX Runtime."""

    input_size: tuple[int, int]
    max_abs_diff: float
    mean_abs_diff: float
    argmax_agreement: float
    pytorch_ms: float
    onnx_ms: float


def export_segmentation_to_onnx(
    checkpoint_path: str | Path,
    output_path: str | Path,
    input_size: tuple[int, int] = (512, 1024),
    opset: int = 18,
    dynamic_axes: bool = True,
    quantize_int8: bool = False,
) -> Path:
    """Export a segmentation checkpoint to a self-contained ONNX graph.

    Args:
        checkpoint_path: Path to the PyTorch ``.pth`` checkpoint.
        output_path: Destination ``.onnx`` path.
        input_size: Reference export ``(height, width)`` resolution (must be divisible by 32).
        opset: ONNX opset version (17 or 18 recommended).
        dynamic_axes: Enable dynamic batch, height, and width axes so one ONNX file
            supports multiple resolutions such as 512x1024 and 384x768.
        quantize_int8: When True, also emit a dynamically quantized INT8 sibling model
            (``<stem>_int8.onnx``) using ``onnxruntime.quantization.quantize_dynamic``.

    Returns:
        Path to the exported FP32 ONNX model file.
    """
    height, width = input_size
    if height % 32 != 0 or width % 32 != 0:
        raise ValueError(
            f"Export input_size must be divisible by 32, got ({height}, {width})."
        )

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    model = load_segmentation_model(checkpoint_path, device=torch.device("cpu"))
    dummy_input = torch.randn(1, 3, height, width, dtype=torch.float32)

    if dynamic_axes:
        batch_dim = torch.export.Dim("batch", min=1, max=8)
        height_dim = 32 * torch.export.Dim("height_div32", min=4, max=64)
        width_dim = 32 * torch.export.Dim("width_div32", min=4, max=64)
        dynamic_shapes = ({0: batch_dim, 2: height_dim, 3: width_dim},)
    else:
        dynamic_shapes = None

    logger.info(
        "Exporting %s -> %s (opset=%d, input=%dx%d, dynamic=%s)",
        checkpoint_path,
        output_file,
        opset,
        height,
        width,
        dynamic_axes,
    )

    try:
        with torch.inference_mode():
            onnx_program = torch.onnx.export(
                model,
                (dummy_input,),
                f=None,
                input_names=["input"],
                output_names=["logits"],
                opset_version=opset,
                dynamo=True,
                external_data=False,
                dynamic_shapes=dynamic_shapes,
                optimize=True,
            )
            assert onnx_program is not None
            onnx_program.save(str(output_file), external_data=False)
    except Exception as exc:
        logger.warning(
            "Dynamo ONNX export failed (%s); falling back to legacy TorchScript ONNX export.",
            exc,
        )
        legacy_dynamic_axes = (
            {
                "input": {0: "batch", 2: "height", 3: "width"},
                "logits": {0: "batch", 2: "height", 3: "width"},
            }
            if dynamic_axes
            else None
        )
        with torch.inference_mode():
            torch.onnx.export(
                model,
                (dummy_input,),
                str(output_file),
                input_names=["input"],
                output_names=["logits"],
                opset_version=min(opset, 17),
                dynamo=False,
                do_constant_folding=True,
                dynamic_axes=legacy_dynamic_axes,
            )

    # Validate the exported ONNX graph structure
    onnx_model = onnx.load(str(output_file))
    onnx.checker.check_model(onnx_model)
    logger.info(
        "Exported and verified ONNX model: %s (%.2f MiB)",
        output_file,
        output_file.stat().st_size / (1024 * 1024),
    )

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = output_file.with_name(f"{output_file.stem}_int8{output_file.suffix}")
        quantize_dynamic(
            model_input=str(output_file),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
        )
        logger.info(
            "Generated dynamic INT8 quantized model: %s (%.2f MiB)",
            int8_path,
            int8_path.stat().st_size / (1024 * 1024),
        )

    return output_file


def verify_onnx_parity(
    checkpoint_path: str | Path,
    onnx_path: str | Path,
    input_size: tuple[int, int] = (512, 1024),
    num_threads: int | None = None,
    benchmark_runs: int = 3,
    seed: int = 42,
) -> ParityReport:
    """Compare PyTorch CPU and ONNX Runtime CPU outputs and latency on identical input.

    Args:
        checkpoint_path: Path to the source PyTorch ``.pth`` checkpoint.
        onnx_path: Path to the exported ``.onnx`` model.
        input_size: Test input ``(height, width)`` resolution.
        num_threads: CPU thread count used for both PyTorch and ONNX Runtime.
        benchmark_runs: Number of timed runs (after 1 warmup run) to average latency.
        seed: Random seed for reproducible test tensors.

    Returns:
        ``ParityReport`` with max/mean abs diff, argmax agreement, and latency in ms.
    """
    threads = configure_cpu_runtime(num_threads)
    rng = np.random.default_rng(seed)
    height, width = input_size
    sample_np = rng.standard_normal((1, 3, height, width), dtype=np.float32)
    sample_tensor = torch.from_numpy(sample_np)

    pt_model = load_segmentation_model(checkpoint_path, device=torch.device("cpu"))
    with torch.inference_mode():
        pt_logits = pt_model(sample_tensor).cpu().numpy()

    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=build_ort_session_options(threads),
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    ort_logits = np.asarray(
        session.run([output_name], {input_name: sample_np})[0],
        dtype=np.float32,
    )

    abs_diff = np.abs(pt_logits - ort_logits)
    max_abs_diff = float(abs_diff.max())
    mean_abs_diff = float(abs_diff.mean())

    pt_mask = np.argmax(pt_logits, axis=1)
    ort_mask = np.argmax(ort_logits, axis=1)
    argmax_agreement = float((pt_mask == ort_mask).mean())

    runs = max(1, benchmark_runs)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(runs):
            _ = pt_model(sample_tensor)
    pytorch_ms = (time.perf_counter() - t0) * 1000.0 / runs

    t0 = time.perf_counter()
    for _ in range(runs):
        _ = session.run([output_name], {input_name: sample_np})
    onnx_ms = (time.perf_counter() - t0) * 1000.0 / runs

    return ParityReport(
        input_size=input_size,
        max_abs_diff=max_abs_diff,
        mean_abs_diff=mean_abs_diff,
        argmax_agreement=argmax_agreement,
        pytorch_ms=pytorch_ms,
        onnx_ms=onnx_ms,
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for ONNX export and verification."""
    parser = argparse.ArgumentParser(
        description="Export SegFormer-B2 segmentation checkpoint to ONNX and verify CPU parity.",
    )
    parser.add_argument(
        "--checkpoint",
        default=str(settings.resolved_seg_model_path),
        help="Path to the PyTorch .pth checkpoint.",
    )
    parser.add_argument(
        "--output",
        default=str(settings.resolved_seg_onnx_path),
        help="Output path for the exported .onnx model.",
    )
    parser.add_argument("--height", type=int, default=512, help="Export input height.")
    parser.add_argument("--width", type=int, default=1024, help="Export input width.")
    parser.add_argument("--opset", type=int, default=18, help="ONNX opset version.")
    parser.add_argument(
        "--static",
        action="store_true",
        help="Export with fixed static input dimensions instead of dynamic H/W axes.",
    )
    parser.add_argument(
        "--quantize-int8",
        action="store_true",
        help="Also generate a dynamically quantized INT8 ONNX model.",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip PyTorch vs ONNX Runtime parity verification after export.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=resolve_cpu_threads(),
        help="Number of CPU threads for parity verification and benchmarking.",
    )
    parser.add_argument(
        "--benchmark-runs",
        type=int,
        default=3,
        help="Number of timed runs for CPU latency comparison.",
    )
    return parser.parse_args()


def main() -> None:
    """Run ONNX export and optional PyTorch vs ONNX Runtime parity verification."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    for noisy_logger in ("onnx_ir", "onnxscript"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
    args = parse_args()

    checkpoint_path = resolve_project_path(args.checkpoint)
    output_path = resolve_project_path(args.output)
    dynamic_axes = not args.static

    exported_path = export_segmentation_to_onnx(
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        input_size=(args.height, args.width),
        opset=args.opset,
        dynamic_axes=dynamic_axes,
        quantize_int8=args.quantize_int8,
    )

    if args.skip_verify:
        return

    sizes_to_verify: list[tuple[int, int]] = [(args.height, args.width)]
    if dynamic_axes and (384, 768) not in sizes_to_verify:
        sizes_to_verify.append((384, 768))

    for size in sizes_to_verify:
        report = verify_onnx_parity(
            checkpoint_path=checkpoint_path,
            onnx_path=exported_path,
            input_size=size,
            num_threads=args.threads,
            benchmark_runs=args.benchmark_runs,
        )
        speedup = report.pytorch_ms / report.onnx_ms if report.onnx_ms > 0 else 0.0
        print(
            f"[Parity {size[0]}x{size[1]}] "
            f"max_abs_diff={report.max_abs_diff:.6f} | "
            f"mean_abs_diff={report.mean_abs_diff:.6f} | "
            f"argmax_agreement={report.argmax_agreement * 100:.4f}% | "
            f"PyTorch={report.pytorch_ms:.1f}ms | "
            f"ORT={report.onnx_ms:.1f}ms ({speedup:.2f}x)"
        )
        if report.argmax_agreement < 0.999:
            raise RuntimeError(
                f"ONNX parity check failed at {size}: "
                f"argmax agreement {report.argmax_agreement:.4%} < 99.9%"
            )


if __name__ == "__main__":
    main()
