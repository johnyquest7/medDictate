"""Native Apple Silicon MLX backend for Google MedASR (LASR Conformer-CTC).

Loads the official google/medasr safetensors checkpoint directly from the local
Hugging Face cache (no third-party converted weights required), folds all 17
BatchNorm1d layers into depthwise Conv1d, fuses QKV projections, and runs all
convolutions/linears in native NLC layout with zero channel transposes using
MLX's fused Metal kernels (mx.fast.layer_norm, mx.fast.scaled_dot_product_attention).
"""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def _rotate_half(x):
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_rope(q, k, cos, sin):
    # q, k: [B, H, T, D]; cos, sin: [1, 1, T, D]
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def _glu_last_dim(x):
    half = x.shape[-1] // 2
    a = x[..., :half]
    b = x[..., half:]
    return a * mx.sigmoid(b)


class _MedASRBlock:
    """Single LASR Conformer block with fused QKV and BN-folded depthwise conv."""

    def __init__(self, weights, prefix, cfg, dtype):
        def w(name):
            return mx.array(weights[f"{prefix}.{name}"]).astype(dtype)

        self.ln_eps = float(cfg.get("layer_norm_eps", 1e-6))
        self.num_heads = int(cfg["num_attention_heads"])
        self.head_dim = int(cfg["hidden_size"]) // self.num_heads
        self.scale = self.head_dim ** -0.5

        ff_w = cfg.get("feed_forward_residual_weights", [1.5, 0.5])
        conv_w = cfg.get("conv_residual_weights", [2.0, 1.0])
        self.ff_res0 = mx.array(ff_w[0], dtype=dtype)
        self.ff_res1 = mx.array(ff_w[1], dtype=dtype)
        self.conv_res0 = mx.array(conv_w[0], dtype=dtype)
        self.conv_res1 = mx.array(conv_w[1], dtype=dtype)

        # LayerNorm weights (no bias in LASR)
        self.norm_ff1 = w("norm_feed_forward1.weight")
        self.norm_attn = w("norm_self_att.weight")
        self.norm_conv = w("norm_conv.weight")
        self.norm_ff2 = w("norm_feed_forward2.weight")
        self.norm_out = w("norm_out.weight")

        # Feed-forward 1 & 2 (stored as [out, in], used as x @ W.T)
        self.ff1_w1 = w("feed_forward1.linear1.weight")
        self.ff1_w2 = w("feed_forward1.linear2.weight")
        self.ff2_w1 = w("feed_forward2.linear1.weight")
        self.ff2_w2 = w("feed_forward2.linear2.weight")

        # Fused QKV projection: [3 * H, H]
        q_w = weights[f"{prefix}.self_attn.q_proj.weight"]
        k_w = weights[f"{prefix}.self_attn.k_proj.weight"]
        v_w = weights[f"{prefix}.self_attn.v_proj.weight"]
        self.qkv_w = mx.array(np.concatenate([q_w, k_w, v_w], axis=0)).astype(dtype)
        self.o_w = w("self_attn.o_proj.weight")

        # Convolution module: 1x1 pointwise convs -> direct GEMM weights [out, in]
        pw1 = weights[f"{prefix}.conv.pointwise_conv1.weight"]
        pw2 = weights[f"{prefix}.conv.pointwise_conv2.weight"]
        self.pw1_w = mx.array(pw1.squeeze(-1)).astype(dtype)
        self.pw2_w = mx.array(pw2.squeeze(-1)).astype(dtype)

        # Fold BatchNorm1d into depthwise Conv1d in float64 for maximum precision
        dw_w = weights[f"{prefix}.conv.depthwise_conv.weight"].astype(np.float64)  # [C, 1, K]
        dw_b = weights.get(f"{prefix}.conv.depthwise_conv.bias")
        dw_b = np.zeros(dw_w.shape[0], dtype=np.float64) if dw_b is None else dw_b.astype(np.float64)

        bn_w = weights[f"{prefix}.conv.norm.weight"].astype(np.float64)
        bn_b = weights[f"{prefix}.conv.norm.bias"].astype(np.float64)
        bn_mean = weights[f"{prefix}.conv.norm.running_mean"].astype(np.float64)
        bn_var = weights[f"{prefix}.conv.norm.running_var"].astype(np.float64)
        bn_eps = 1e-5  # PyTorch nn.BatchNorm1d default eps

        scale = bn_w / np.sqrt(bn_var + bn_eps)
        folded_w = dw_w * scale[:, None, None]              # [C, 1, K]
        folded_b = (dw_b - bn_mean) * scale + bn_b          # [C]

        # MLX conv1d expects weight shape [C_out, K, C_in_per_group] = [C, K, 1]
        self.dw_w = mx.array(np.transpose(folded_w, (0, 2, 1)).astype(np.float32)).astype(dtype)
        self.dw_b = mx.array(folded_b.astype(np.float32)).astype(dtype)
        self.dw_groups = int(dw_w.shape[0])
        k_size = int(dw_w.shape[2])
        # PyTorch Conv1d(padding="same") pads (floor((k-1)/2), ceil((k-1)/2))
        self.pad_left = (k_size - 1) // 2
        self.pad_right = k_size - 1 - self.pad_left

    def __call__(self, x, cos, sin):
        # 1. Feed-Forward 1
        h = mx.fast.layer_norm(x, self.norm_ff1, None, self.ln_eps)
        h = nn.silu(h @ self.ff1_w1.T) @ self.ff1_w2.T
        x = self.ff_res0 * x + self.ff_res1 * h

        # 2. Multi-Head Self-Attention with RoPE + Flash/Tiled Metal SDPA
        h = mx.fast.layer_norm(x, self.norm_attn, None, self.ln_eps)
        b, t, c = h.shape
        qkv = h @ self.qkv_w.T
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        q, k = _apply_rope(q, k, cos, sin)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn = attn.transpose(0, 2, 1, 3).reshape(b, t, c)
        x = x + (attn @ self.o_w.T)

        # 3. Conformer Convolution Module (native NLC layout, zero transposes)
        h = mx.fast.layer_norm(x, self.norm_conv, None, self.ln_eps)
        h = _glu_last_dim(h @ self.pw1_w.T)
        h = mx.pad(h, [(0, 0), (self.pad_left, self.pad_right), (0, 0)])
        h = mx.conv1d(h, self.dw_w, stride=1, padding=0, groups=self.dw_groups) + self.dw_b
        h = nn.silu(h)
        h = h @ self.pw2_w.T
        x = self.conv_res0 * x + self.conv_res1 * h

        # 4. Feed-Forward 2
        h = mx.fast.layer_norm(x, self.norm_ff2, None, self.ln_eps)
        h = nn.silu(h @ self.ff2_w1.T) @ self.ff2_w2.T
        x = self.ff_res0 * x + self.ff_res1 * h

        return mx.fast.layer_norm(x, self.norm_out, None, self.ln_eps)


class MedASRMLX:
    """Lossless MLX implementation of Google MedASR (LasrForCTC).

    Defaults to bfloat16 (matching MedASR's TPU v5e dynamic range; pure float16
    overflows in the subsampler on real speech).
    """

    def __init__(self, weights, config, dtype=mx.bfloat16):
        enc_cfg = config.get("encoder_config", config)
        self.dtype = dtype
        # MedASR subsampler activations can exceed float16 max (65504); keep subsampler in fp32 if fp16 is forced
        self.sub_dtype = mx.float32 if dtype == mx.float16 else dtype
        self.ln_eps = float(enc_cfg.get("layer_norm_eps", 1e-6))
        self.subsampling_stride = int(enc_cfg.get("subsampling_conv_stride", 2))
        self.head_dim = int(enc_cfg["hidden_size"]) // int(enc_cfg["num_attention_heads"])
        rope_theta = float(enc_cfg.get("rope_parameters", {}).get("rope_theta", 10000.0))

        # Precompute RoPE inverse frequencies in float32 (matching PyTorch)
        inv_freq = 1.0 / (rope_theta ** (np.arange(0, self.head_dim, 2, dtype=np.float32) / self.head_dim))
        self._inv_freq = mx.array(inv_freq, dtype=mx.float32)
        self._rope_cache = {}

        # Subsampler
        sd = self.sub_dtype
        self.sub_d0_w = mx.array(weights["encoder.subsampler.dense_0.weight"]).astype(sd)
        self.sub_d0_b = mx.array(weights["encoder.subsampler.dense_0.bias"]).astype(sd)
        # PyTorch Conv1d [out, in, k] -> MLX conv1d [out, k, in]
        self.sub_c0_w = mx.array(
            np.transpose(weights["encoder.subsampler.conv_0.weight"], (0, 2, 1))
        ).astype(sd)
        self.sub_c0_b = mx.array(weights["encoder.subsampler.conv_0.bias"]).astype(sd)
        self.sub_c1_w = mx.array(
            np.transpose(weights["encoder.subsampler.conv_1.weight"], (0, 2, 1))
        ).astype(sd)
        self.sub_c1_b = mx.array(weights["encoder.subsampler.conv_1.bias"]).astype(sd)
        self.sub_d1_w = mx.array(weights["encoder.subsampler.dense_1.weight"]).astype(sd)
        self.sub_d1_b = mx.array(weights["encoder.subsampler.dense_1.bias"]).astype(sd)

        # 17 Conformer blocks
        n_layers = int(enc_cfg["num_hidden_layers"])
        self.layers = [
            _MedASRBlock(weights, f"encoder.layers.{i}", enc_cfg, dtype)
            for i in range(n_layers)
        ]

        # Output LayerNorm & CTC head (1x1 Conv1d -> direct GEMM)
        self.out_norm = mx.array(weights["encoder.out_norm.weight"]).astype(dtype)
        self.ctc_w = mx.array(weights["ctc_head.weight"].squeeze(-1)).astype(dtype)
        self.ctc_b = mx.array(weights["ctc_head.bias"]).astype(dtype)

        # Materialize all weights up front so first dictation has zero lazy-conversion stall
        self._materialize()

    def _materialize(self):
        arrs = [
            self._inv_freq, self.sub_d0_w, self.sub_d0_b, self.sub_c0_w, self.sub_c0_b,
            self.sub_c1_w, self.sub_c1_b, self.sub_d1_w, self.sub_d1_b,
            self.out_norm, self.ctc_w, self.ctc_b,
        ]
        for blk in self.layers:
            arrs.extend([
                blk.ff_res0, blk.ff_res1, blk.conv_res0, blk.conv_res1,
                blk.norm_ff1, blk.norm_attn, blk.norm_conv, blk.norm_ff2, blk.norm_out,
                blk.ff1_w1, blk.ff1_w2, blk.ff2_w1, blk.ff2_w2,
                blk.qkv_w, blk.o_w, blk.pw1_w, blk.pw2_w, blk.dw_w, blk.dw_b,
            ])
        mx.eval(*arrs)

    def _get_rope(self, seq_len):
        cached = self._rope_cache.get(seq_len)
        if cached is not None:
            return cached
        pos = mx.arange(seq_len, dtype=mx.float32)[:, None]
        freqs = pos * self._inv_freq[None, :]
        emb = mx.concatenate([freqs, freqs], axis=-1)
        cos = mx.cos(emb).astype(self.dtype)[None, None, :, :]
        sin = mx.sin(emb).astype(self.dtype)[None, None, :, :]
        mx.eval(cos, sin)
        if len(self._rope_cache) > 16:
            self._rope_cache.clear()
        self._rope_cache[seq_len] = (cos, sin)
        return cos, sin

    def forward_numpy(self, input_features: np.ndarray) -> np.ndarray:
        """Run encoder on numpy [B, T_mel, 128] features and return float32 [B, T_out, V] logits."""
        x = mx.array(input_features).astype(self.sub_dtype)
        # Subsampler
        x = nn.relu(x @ self.sub_d0_w.T + self.sub_d0_b)
        x = nn.relu(mx.conv1d(x, self.sub_c0_w, stride=self.subsampling_stride, padding=0) + self.sub_c0_b)
        x = nn.relu(mx.conv1d(x, self.sub_c1_w, stride=self.subsampling_stride, padding=0) + self.sub_c1_b)
        x = x @ self.sub_d1_w.T + self.sub_d1_b
        if self.sub_dtype != self.dtype:
            x = x.astype(self.dtype)

        cos, sin = self._get_rope(x.shape[1])
        for blk in self.layers:
            x = blk(x, cos, sin)

        x = mx.fast.layer_norm(x, self.out_norm, None, self.ln_eps)
        logits = (x @ self.ctc_w.T + self.ctc_b).astype(mx.float32)
        mx.eval(logits)
        return np.array(logits, copy=False)

    @classmethod
    def from_pretrained(cls, model_id="google/medasr", precision="bf16"):
        """Load directly from a local directory or the Hugging Face google/medasr checkpoint."""
        from safetensors.numpy import load_file

        local_dir = Path(model_id)
        if local_dir.is_dir():
            cfg_path = local_dir / "config.json"
            weights_path = local_dir / "model.safetensors"
        else:
            from huggingface_hub import hf_hub_download
            cfg_path = hf_hub_download(model_id, filename="config.json")
            weights_path = hf_hub_download(model_id, filename="model.safetensors")

        config = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        weights = load_file(str(weights_path))

        dtype_map = {"bf16": mx.bfloat16, "fp16": mx.float16, "fp32": mx.float32}
        dtype = dtype_map.get(precision, mx.bfloat16)
        return cls(weights, config, dtype=dtype)
