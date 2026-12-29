#!/usr/bin/env python3
"""
将面壁智能 OpenBMB/MiniCPM4-0.5B 导出为满血 ANE Core ML 模型（12 + 12 两段分片）：
  - 24 层, hidden=1024, intermediate=4096, 16 Q heads / 2 KV heads (head_dim=64), vocab=73,448
  - 精准还原 MiniCPM4 muP 缩放 (scale_emb=12, scale_depth=1.4, dim_model_base=256) 与 LongRoPE
  - 全程 4D 1x1 Conv2d + INT8 per-channel + STEP=4 + MAX_SEQ=128 Stateful KV-Cache
  - 残差流恒等缩放防 ANE 纯 FP16 溢出 + 8 块切分 lm_head (每块 9,181 < 16,384)
"""

import json
import math
import shutil
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file
import coremltools as ct
import coremltools.optimize as cto

STEP_LEN = 4
MAX_SEQ_LEN = 128
SPLIT_LAYER = 12
LM_HEAD_CHUNKS = 8      # 73448 / 8 = 9181 (< 16384 ANE 单维上限)
RESIDUAL_SCALE = 0.25   # 残差流全局恒等缩小 4 倍，防 ANE 纯 FP16 溢出


def weight_to_conv1x1(w: torch.Tensor, scale: float = 1.0) -> nn.Conv2d:
    out_c, in_c = w.shape
    conv = nn.Conv2d(in_c, out_c, kernel_size=1, bias=False)
    with torch.no_grad():
        conv.weight.copy_(w.detach().float().view(out_c, in_c, 1, 1) * scale)
    return conv


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class RMSNorm4D(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float):
        super().__init__()
        self.register_buffer("weight", weight.detach().clone().float().view(1, -1, 1, 1))
        self.inv_scale = 1.0 / 16.0
        self.scaled_eps = eps * (RESIDUAL_SCALE ** 2) * (self.inv_scale ** 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = x * self.inv_scale
        var = xs.pow(2).mean(dim=1, keepdim=True)
        return xs * torch.rsqrt(var + self.scaled_eps) * self.weight


def make_minicpm4_rope_tables(cfg: dict, max_seq_len: int):
    head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
    base = float(cfg.get("rope_theta", 10000.0))
    short_factor = torch.tensor(cfg["rope_scaling"]["short_factor"], dtype=torch.float32)
    inv_freq = 1.0 / (short_factor * (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    scale = cfg["max_position_embeddings"] / cfg["rope_scaling"]["original_max_position_embeddings"]
    scaling_factor = math.sqrt(1.0 + math.log(scale) / math.log(cfg["rope_scaling"]["original_max_position_embeddings"])) if scale > 1.0 else 1.0
    return emb.cos() * scaling_factor, emb.sin() * scaling_factor


class MiniCPM4PartBase(nn.Module):
    def __init__(self, cfg: dict, weights: dict, layer_indices: list[int]):
        super().__init__()
        self.num_layers = len(layer_indices)
        self.total_layers = cfg["num_hidden_layers"]
        self.num_heads = cfg["num_attention_heads"]
        self.num_kv_heads = cfg["num_key_value_heads"]
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.hidden_size = cfg["hidden_size"]
        self.head_dim = self.hidden_size // self.num_heads
        self.vocab_size = cfg["vocab_size"]
        self.scale = float(self.head_dim ** -0.5)

        # MiniCPM muP 残差缩放系数 × 全局防溢出缩放
        residual_mult = (cfg["scale_depth"] / math.sqrt(self.total_layers)) * RESIDUAL_SCALE

        cos_t, sin_t = make_minicpm4_rope_tables(cfg, MAX_SEQ_LEN)
        self.register_buffer("cos_table", cos_t)
        self.register_buffer("sin_table", sin_t)

        eps = float(cfg["rms_norm_eps"])
        self.layers = nn.ModuleList()
        for layer_idx in layer_indices:
            prefix = f"model.layers.{layer_idx}"
            block = nn.Module()
            block.input_layernorm = RMSNorm4D(weights[f"{prefix}.input_layernorm.weight"], eps)
            block.q_proj = weight_to_conv1x1(weights[f"{prefix}.self_attn.q_proj.weight"])
            block.k_proj = weight_to_conv1x1(weights[f"{prefix}.self_attn.k_proj.weight"])
            block.v_proj = weight_to_conv1x1(weights[f"{prefix}.self_attn.v_proj.weight"])
            block.o_proj = weight_to_conv1x1(weights[f"{prefix}.self_attn.o_proj.weight"], residual_mult)
            block.post_attention_layernorm = RMSNorm4D(weights[f"{prefix}.post_attention_layernorm.weight"], eps)
            block.gate_proj = weight_to_conv1x1(weights[f"{prefix}.mlp.gate_proj.weight"])
            block.up_proj = weight_to_conv1x1(weights[f"{prefix}.mlp.up_proj.weight"])
            block.down_proj = weight_to_conv1x1(weights[f"{prefix}.mlp.down_proj.weight"], residual_mult)
            self.layers.append(block)

        for idx in range(self.num_layers):
            self.register_buffer(
                f"kv_cache_{idx}",
                torch.zeros(2, self.num_kv_heads, MAX_SEQ_LEN, self.head_dim, dtype=torch.float32),
            )

    def reset_caches(self) -> None:
        for idx in range(self.num_layers):
            getattr(self, f"kv_cache_{idx}").zero_()

    def run_layers(self, x, position_ids, write_mask, keep_mask, causal_mask):
        cos = self.cos_table.index_select(0, position_ids).view(1, 1, STEP_LEN, self.head_dim)
        sin = self.sin_table.index_select(0, position_ids).view(1, 1, STEP_LEN, self.head_dim)

        for idx, layer in enumerate(self.layers):
            residual = x
            h = layer.input_layernorm(x)

            q = layer.q_proj(h).view(1, self.num_heads, self.head_dim, STEP_LEN).transpose(2, 3)
            k = layer.k_proj(h).view(1, self.num_kv_heads, self.head_dim, STEP_LEN).transpose(2, 3)
            v = layer.v_proj(h).view(1, self.num_kv_heads, self.head_dim, STEP_LEN).transpose(2, 3)

            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)

            kv_buf = getattr(self, f"kv_cache_{idx}")
            kv_new = torch.cat((k, v), dim=0)
            kv_full = kv_buf * keep_mask + torch.matmul(write_mask, kv_new)
            kv_buf.copy_(kv_full)

            q_4d = q.view(self.num_kv_heads, self.num_kv_groups, STEP_LEN, self.head_dim)
            k_4d = kv_full[0:1].view(self.num_kv_heads, 1, MAX_SEQ_LEN, self.head_dim)
            v_4d = kv_full[1:2].view(self.num_kv_heads, 1, MAX_SEQ_LEN, self.head_dim)

            attn_weights = torch.matmul(q_4d, k_4d.transpose(-1, -2)) * self.scale + causal_mask
            attn_probs = torch.softmax(attn_weights, dim=-1)
            attn_out = torch.matmul(attn_probs, v_4d)

            attn_out = attn_out.reshape(1, self.num_heads, STEP_LEN, self.head_dim).transpose(2, 3)
            attn_out = attn_out.contiguous().view(1, self.num_heads * self.head_dim, 1, STEP_LEN)
            x = residual + layer.o_proj(attn_out)

            residual = x
            h = layer.post_attention_layernorm(x)
            x = residual + layer.down_proj(torch.nn.functional.silu(layer.gate_proj(h)) * layer.up_proj(h))
        return x


class MiniCPM4Part1(MiniCPM4PartBase):
    def __init__(self, cfg: dict, weights: dict):
        super().__init__(cfg, weights, list(range(0, SPLIT_LAYER)))
        emb_w = weights["model.embed_tokens.weight"].detach().float()
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        with torch.no_grad():
            self.embed_tokens.weight.copy_(emb_w * float(cfg["scale_emb"]) * RESIDUAL_SCALE)

    def forward(self, input_ids, position_ids, write_mask, keep_mask, causal_mask):
        x = self.embed_tokens(input_ids).transpose(1, 2).unsqueeze(2)
        return self.run_layers(x, position_ids, write_mask, keep_mask, causal_mask)


class MiniCPM4Part2(MiniCPM4PartBase):
    def __init__(self, cfg: dict, weights: dict):
        super().__init__(cfg, weights, list(range(SPLIT_LAYER, cfg["num_hidden_layers"])))
        self.norm = RMSNorm4D(weights["model.norm.weight"], float(cfg["rms_norm_eps"]))

        # MiniCPM4 lm_head 权重与 embed_tokens 共享（tie_word_embeddings），并乘以 dim_model_base / hidden_size
        lm_w = weights.get("lm_head.weight", weights["model.embed_tokens.weight"]).detach().float()
        lm_scale = float(cfg["dim_model_base"]) / float(cfg["hidden_size"])
        chunk_size = self.vocab_size // LM_HEAD_CHUNKS
        assert self.vocab_size % LM_HEAD_CHUNKS == 0
        self.lm_head_chunks = nn.ModuleList([
            weight_to_conv1x1(lm_w[i * chunk_size : (i + 1) * chunk_size], lm_scale)
            for i in range(LM_HEAD_CHUNKS)
        ])

    def forward(self, hidden_states, position_ids, write_mask, keep_mask, causal_mask, out_slot):
        x = self.run_layers(hidden_states, position_ids, write_mask, keep_mask, causal_mask)
        x = self.norm(x)
        all_logits = torch.cat([head(x) for head in self.lm_head_chunks], dim=1)
        return all_logits.index_select(3, out_slot).view(1, self.vocab_size)


def make_step_masks(start_pos: int, valid_count: int):
    pos_ids = [min(start_pos + i, MAX_SEQ_LEN - 1) for i in range(STEP_LEN)]
    write_mask = np.zeros((1, 1, MAX_SEQ_LEN, STEP_LEN), dtype=np.float32)
    keep_mask = np.ones((1, 1, MAX_SEQ_LEN, 1), dtype=np.float32)
    causal_mask = np.full((1, 1, STEP_LEN, MAX_SEQ_LEN), -1e4, dtype=np.float32)
    for i in range(valid_count):
        p = start_pos + i
        write_mask[0, 0, p, i] = 1.0
        keep_mask[0, 0, p, 0] = 0.0
        causal_mask[0, 0, i, : p + 1] = 0.0
    for i in range(valid_count, STEP_LEN):
        causal_mask[0, 0, i, 0] = 0.0
    return (
        np.array(pos_ids, dtype=np.int32),
        write_mask,
        keep_mask,
        causal_mask,
        np.array([valid_count - 1], dtype=np.int32),
    )


def convert_and_quantize_int8(module: MiniCPM4PartBase, dummy_inputs, ct_inputs, ct_outputs, out_path: Path) -> None:
    with torch.no_grad():
        exported = torch.export.export(module, dummy_inputs).run_decompositions({})
    module.reset_caches()

    states = [
        ct.StateType(
            wrapped_type=ct.TensorType(
                shape=(2, module.num_kv_heads, MAX_SEQ_LEN, module.head_dim),
                dtype=np.float16,
            ),
            name=f"kv_cache_{idx}",
        )
        for idx in range(module.num_layers)
    ]

    mlmodel = ct.convert(
        exported,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        inputs=ct_inputs,
        outputs=ct_outputs,
        states=states,
    )

    int8_cfg = cto.coreml.OpLinearQuantizerConfig(
        mode="linear_symmetric",
        dtype="int8",
        granularity="per_channel",
        weight_threshold=512,
    )
    mlmodel_q = cto.coreml.linear_quantize_weights(
        mlmodel,
        config=cto.coreml.OptimizationConfig(op_type_configs={"conv": int8_cfg}),
    )

    if out_path.exists():
        shutil.rmtree(out_path)
    mlmodel_q.save(str(out_path))
    size_mb = sum(p.stat().st_size for p in out_path.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"==> 已导出 (MiniCPM4-0.5B INT8 满血 ANE 版): {out_path.name} ({size_mb:.1f} MB)")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    model_dir = root / "models" / "MiniCPM4-0.5B"
    res_dir = root / "iPhoneComputeBench" / "Resources"
    res_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_dir / "tokenizer.json", res_dir / "minicpm4_tokenizer.json")

    cfg = json.load(open(model_dir / "config.json"))
    print("==> 加载 MiniCPM4-0.5B safetensors 权重...")
    weights = load_file(str(model_dir / "model.safetensors"))

    part1 = MiniCPM4Part1(cfg, weights).eval()
    part2 = MiniCPM4Part2(cfg, weights).eval()

    pos_ids, wm, km, cm, out_slot = make_step_masks(0, STEP_LEN)
    t_pos = torch.tensor(pos_ids, dtype=torch.int32)
    t_wm = torch.tensor(wm, dtype=torch.float32)
    t_km = torch.tensor(km, dtype=torch.float32)
    t_cm = torch.tensor(cm, dtype=torch.float32)
    t_slot = torch.tensor(out_slot, dtype=torch.int32)

    common_ct_inputs = [
        ct.TensorType(name="position_ids", shape=(STEP_LEN,), dtype=np.int32),
        ct.TensorType(name="write_mask", shape=(1, 1, MAX_SEQ_LEN, STEP_LEN), dtype=np.float16),
        ct.TensorType(name="keep_mask", shape=(1, 1, MAX_SEQ_LEN, 1), dtype=np.float16),
        ct.TensorType(name="causal_mask", shape=(1, 1, STEP_LEN, MAX_SEQ_LEN), dtype=np.float16),
    ]

    print("==> [1/2] 导出 MiniCPM4_Part1 (Embed + Layers 0..11)...")
    convert_and_quantize_int8(
        part1,
        (torch.zeros(1, STEP_LEN, dtype=torch.int32), t_pos, t_wm, t_km, t_cm),
        [ct.TensorType(name="input_ids", shape=(1, STEP_LEN), dtype=np.int32)] + common_ct_inputs,
        [ct.TensorType(name="hidden_states", dtype=np.float16)],
        res_dir / "MiniCPM4_Part1.mlpackage",
    )

    print("==> [2/2] 导出 MiniCPM4_Part2 (Layers 12..23 + Norm + 8-chunk LM Head)...")
    convert_and_quantize_int8(
        part2,
        (torch.zeros(1, cfg["hidden_size"], 1, STEP_LEN, dtype=torch.float32), t_pos, t_wm, t_km, t_cm, t_slot),
        [ct.TensorType(name="hidden_states", shape=(1, cfg["hidden_size"], 1, STEP_LEN), dtype=np.float16)]
        + common_ct_inputs
        + [ct.TensorType(name="out_slot", shape=(1,), dtype=np.int32)],
        [ct.TensorType(name="logits", dtype=np.float32)],
        res_dir / "MiniCPM4_Part2.mlpackage",
    )


if __name__ == "__main__":
    main()
