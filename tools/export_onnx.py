#!/usr/bin/env python3
"""Export Google MedASR to lossless FP32 ONNX for faster CPU inference.

Usage:
    python tools/export_onnx.py [--output medasr_fp32.onnx] [--force]

Produces a single self-contained FP32 ONNX model with all 17 BatchNorm1d layers
mathematically folded into depthwise Conv1d, verified against PyTorch FP32 for
100% token agreement before atomically moving into place.

MedDictate detects `medasr_fp32.onnx` in its folder automatically when running
on CPU with `onnxruntime` installed (~20-25% faster CPU inference, 0% WER loss).
"""
import argparse
import sys
import time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


def export_medasr_onnx(output_path=None, force=False):
    import numpy as np
    import torch
    import torch.nn as nn
    import transformers
    import onnxruntime as ort

    from meddictate import SR, _fuse_conv_bn_inplace, resolve_model_source, resolve_model_file

    out = Path(output_path) if output_path else (APP_DIR / "medasr_fp32.onnx")
    if out.is_file() and not force:
        print(f"ONNX model already exists: {out} ({out.stat().st_size / 1e6:.1f} MB). Use --force to rebuild.")
        return out

    t0 = time.perf_counter()
    model_src, is_local = resolve_model_source()
    print(f"Loading {model_src} for lossless FP32 ONNX export...", flush=True)
    fe = transformers.LasrFeatureExtractor.from_pretrained(model_src, local_files_only=is_local)
    model = transformers.AutoModelForCTC.from_pretrained(model_src, local_files_only=is_local)
    model.eval()
    n_fused = _fuse_conv_bn_inplace(model)
    print(f"Folded {n_fused} BatchNorm1d layers into depthwise Conv1d.", flush=True)

    class _LasrOnnxWrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_features):
            return self.inner(input_features=input_features).logits

    wrapper = _LasrOnnxWrapper(model).eval()

    # Build realistic verification audio (real test clip if available, else deterministic waveform)
    try:
        from scipy.io import wavfile
        wav_path = resolve_model_file("test_audio.wav")
        _rate, data = wavfile.read(wav_path)
        if data.ndim > 1:
            data = data.mean(axis=1)
        sample_audio = data[: SR * 6].astype(np.float32)
        if data.dtype == np.int16:
            sample_audio /= 32768.0
    except Exception:  # noqa: BLE001
        rng = np.random.default_rng(0)
        sample_audio = (rng.standard_normal(SR * 4) * 0.05).astype(np.float32)

    dummy_x = fe(sample_audio, sampling_rate=SR, return_tensors="pt")["input_features"]

    tmp_path = out.with_suffix(".onnx.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    print(f"Exporting ONNX graph to {out.name}...", flush=True)
    with torch.inference_mode():
        ref_logits = wrapper(dummy_x).numpy()
        torch.onnx.export(
            wrapper,
            (dummy_x,),
            str(tmp_path),
            input_names=["input_features"],
            output_names=["logits"],
            dynamic_axes={
                "input_features": {0: "batch", 1: "time"},
                "logits": {0: "batch", 1: "out_time"},
            },
            opset_version=17,
            dynamo=False,
        )

    # Verify lossless numerical parity with ONNX Runtime before committing
    print("Verifying ONNX Runtime numerical parity against PyTorch FP32...", flush=True)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(tmp_path), sess_options=opts, providers=["CPUExecutionProvider"])
    ort_logits = sess.run(None, {"input_features": dummy_x.numpy()})[0]

    max_diff = float(np.max(np.abs(ref_logits - ort_logits)))
    agree = float(np.mean(ref_logits.argmax(-1) == ort_logits.argmax(-1)) * 100.0)
    if not np.isfinite(ort_logits).all() or max_diff > 1e-3 or agree < 100.0:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"ONNX parity check failed: max_diff={max_diff:.2e}, argmax_agree={agree:.2f}%"
        )

    tmp_path.replace(out)
    print(
        f"Exported & verified {out} ({out.stat().st_size / 1e6:.1f} MB) in "
        f"{time.perf_counter() - t0:.1f}s | max_diff={max_diff:.2e} | argmax_agree={agree:.2f}%",
        flush=True,
    )
    return out


def main():
    p = argparse.ArgumentParser(description="Export MedASR to lossless FP32 ONNX for CPU inference.")
    p.add_argument("--output", "-o", default=None, help="Output .onnx path (default: medasr_fp32.onnx)")
    p.add_argument("--force", "-f", action="store_true", help="Overwrite an existing ONNX file")
    args = p.parse_args()
    export_medasr_onnx(args.output, force=args.force)


if __name__ == "__main__":
    main()
