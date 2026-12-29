#!/usr/bin/env python3
"""
Qwen3-0.6B 终极平衡版（高精度无乱码 + 满血 ANE + 高速 KV-Cache）：
  1. INT8 per-channel 权重量化（精度几乎无损，彻底消除 4-bit uniform 乱码，全 212 层含 lm_head 均压缩）
  2. 全程 4D 1x1 Conv2d (NCHW: [1, C, 1, 4])，固定 STEP_LEN = 4 槽位
     -> 实测 INT8 + 1x1 Conv2d 在 seq=4 即触发 100% ANE，比无缓存 seq=64 算量暴降 16 倍！
  3. 14+14 两段分片 + 每层合并 Stateful KV-Cache (MAX_SEQ = 128)
     -> 既支持 128 tokens 完整流式对话，又满足 ANE 单图大小与 State 数量限制。
"""

import shutil
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import coremltools as ct
import coremltools.optimize as cto
from transformers import AutoModelForCausalLM, AutoTokenizer

STEP_LEN = 4
MAX_SEQ_LEN = 128
SPLIT_LAYER = 14
LM_HEAD_CHUNKS = 16  # 151936 / 16 = 9496 (< 16384)
RESIDUAL_SCALE = 0.125  # 残差流全局恒等缩小 8 倍，彻底消除 Qwen3 在 ANE 纯 FP16 下的 ~8000 离群值 inf 溢出


def linear_to_conv1x1(linear: nn.Linear, weight_scale: float = 1.0) -> nn.Conv2d:
    out_c, in_c = linear.weight.shape
    conv = nn.Conv2d(in_c, out_c, kernel_size=1, bias=False)
    with torch.no_grad():
        conv.weight.copy_(linear.weight.detach().float().view(out_c, in_c, 1, 1) * weight_scale)
    return conv


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class RMSNorm4D(nn.Module):
    """适配 RESIDUAL_SCALE 缩放后的 4D RMSNorm（eps 同步缩放，数学 100% 等价且绝不溢出 FP16）"""
    def __init__(self, weight: torch.Tensor, eps: float):
        super().__init__()
        self.register_buffer("weight", weight.detach().clone().float().view(1, -1, 1, 1))
        self.inv_scale = 1.0 / 16.0
        self.scaled_eps = eps * (RESIDUAL_SCALE ** 2) * (self.inv_scale ** 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = x * self.inv_scale
        var = xs.pow(2).mean(dim=1, keepdim=True)
        return xs * torch.rsqrt(var + self.scaled_eps) * self.weight


class RMSNormLastDim(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float):
        super().__init__()
        self.register_buffer("weight", weight.detach().clone().float())
        self.eps = eps
        self.inv_scale = 1.0 / 64.0
        self.scaled_eps = eps * (self.inv_scale ** 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = x * self.inv_scale
        var = xs.pow(2).mean(dim=-1, keepdim=True)
        return xs * torch.rsqrt(var + self.scaled_eps) * self.weight


def make_rope_tables(cfg, max_seq_len: int):
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    rope_theta = getattr(cfg, "rope_theta", 1000000.0)
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)  # [max_seq_len, head_dim]
    return emb.cos(), emb.sin()


def clone_layers_conv1x1(hf_layers, rms_norm_eps: float) -> nn.ModuleList:
    blocks = nn.ModuleList()
    for layer in hf_layers:
        block = nn.Module()
        block.input_layernorm = RMSNorm4D(layer.input_layernorm.weight, rms_norm_eps)
        block.q_proj = linear_to_conv1x1(layer.self_attn.q_proj)
        block.k_proj = linear_to_conv1x1(layer.self_attn.k_proj)
        block.v_proj = linear_to_conv1x1(layer.self_attn.v_proj)
        block.o_proj = linear_to_conv1x1(layer.self_attn.o_proj, RESIDUAL_SCALE)
        block.q_norm = RMSNormLastDim(layer.self_attn.q_norm.weight, rms_norm_eps)
        block.k_norm = RMSNormLastDim(layer.self_attn.k_norm.weight, rms_norm_eps)
        block.post_attention_layernorm = RMSNorm4D(layer.post_attention_layernorm.weight, rms_norm_eps)
        block.gate_proj = linear_to_conv1x1(layer.mlp.gate_proj)
        block.up_proj = linear_to_conv1x1(layer.mlp.up_proj)
        block.down_proj = linear_to_conv1x1(layer.mlp.down_proj, RESIDUAL_SCALE)
        blocks.append(block)
    return blocks


class ANEStatefulPartBase(nn.Module):
    def __init__(self, cfg, hf_layers):
        super().__init__()
        self.num_layers = len(hf_layers)
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.hidden_size = cfg.hidden_size
        self.vocab_size = cfg.vocab_size
        self.scale = float(self.head_dim ** -0.5)

        cos_t, sin_t = make_rope_tables(cfg, MAX_SEQ_LEN)
        self.register_buffer("cos_table", cos_t)  # [128, 128]
        self.register_buffer("sin_table", sin_t)  # [128, 128]
        self.layers = clone_layers_conv1x1(hf_layers, cfg.rms_norm_eps)

        # 每层 1 个合并 KV State: [2, 8, 128, 128]
        for idx in range(self.num_layers):
            self.register_buffer(
                f"kv_cache_{idx}",
                torch.zeros(2, self.num_kv_heads, MAX_SEQ_LEN, self.head_dim, dtype=torch.float32),
            )

    def reset_caches(self) -> None:
        for idx in range(self.num_layers):
            getattr(self, f"kv_cache_{idx}").zero_()

    def run_layers(
        self,
        x: torch.Tensor,            # [1, C, 1, STEP_LEN]
        position_ids: torch.Tensor, # [STEP_LEN] int32
        write_mask: torch.Tensor,   # [1, 1, MAX_SEQ_LEN, STEP_LEN] float32 (把 STEP_LEN 个新 KV 写入对应位置)
        keep_mask: torch.Tensor,    # [1, 1, MAX_SEQ_LEN, 1] float32 (未被覆盖的旧槽位为 1, 本步写入槽位为 0)
        causal_mask: torch.Tensor,  # [1, 1, STEP_LEN, MAX_SEQ_LEN] float32
    ) -> torch.Tensor:
        # 查 STEP_LEN 个位置的 RoPE: [1, 1, STEP_LEN, head_dim]
        cos = self.cos_table.index_select(0, position_ids).view(1, 1, STEP_LEN, self.head_dim)
        sin = self.sin_table.index_select(0, position_ids).view(1, 1, STEP_LEN, self.head_dim)

        for idx, layer in enumerate(self.layers):
            residual = x
            h = layer.input_layernorm(x)

            # 1x1 Conv2d 投影 -> [1, H, STEP_LEN, D]
            q = layer.q_proj(h).view(1, self.num_heads, self.head_dim, STEP_LEN).transpose(2, 3)
            k = layer.k_proj(h).view(1, self.num_kv_heads, self.head_dim, STEP_LEN).transpose(2, 3)
            v = layer.v_proj(h).view(1, self.num_kv_heads, self.head_dim, STEP_LEN).transpose(2, 3)

            q = layer.q_norm(q)
            k = layer.k_norm(k)
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)

            # 用纯矩阵乘 scatter 将 [2, 8, STEP_LEN, 128] 写入 [2, 8, MAX_SEQ_LEN, 128]，零动态索引、ANE 100% 兼容
            kv_buf = getattr(self, f"kv_cache_{idx}")          # [2, 8, 128, 128]
            kv_new = torch.cat((k, v), dim=0)                   # [2, 8, STEP_LEN, 128]
            kv_scattered = torch.matmul(write_mask, kv_new)     # [2, 8, 128, 128]
            kv_full = kv_buf * keep_mask + kv_scattered
            kv_buf.copy_(kv_full)

            # 全程 4D GQA Attention
            q_4d = q.view(self.num_kv_heads, self.num_kv_groups, STEP_LEN, self.head_dim)
            k_4d = kv_full[0:1].view(self.num_kv_heads, 1, MAX_SEQ_LEN, self.head_dim)
            v_4d = kv_full[1:2].view(self.num_kv_heads, 1, MAX_SEQ_LEN, self.head_dim)

            attn_weights = torch.matmul(q_4d, k_4d.transpose(-1, -2)) * self.scale + causal_mask
            attn_probs = torch.softmax(attn_weights, dim=-1)
            attn_out = torch.matmul(attn_probs, v_4d)  # [8, 2, STEP_LEN, 128]

            attn_out = attn_out.reshape(1, self.num_heads, STEP_LEN, self.head_dim).transpose(2, 3)
            attn_out = attn_out.contiguous().view(1, self.num_heads * self.head_dim, 1, STEP_LEN)
            x = residual + layer.o_proj(attn_out)

            # SwiGLU MLP (4D 1x1 Conv2d)
            residual = x
            h = layer.post_attention_layernorm(x)
            x = residual + layer.down_proj(torch.nn.functional.silu(layer.gate_proj(h)) * layer.up_proj(h))
        return x


class ANEStatefulPart1(ANEStatefulPartBase):
    def __init__(self, hf_model):
        super().__init__(hf_model.config, hf_model.model.layers[:SPLIT_LAYER])
        self.embed_tokens = hf_model.model.embed_tokens

    def forward(self, input_ids, position_ids, write_mask, keep_mask, causal_mask):
        # input_ids: [1, STEP_LEN] int32 -> [1, C, 1, STEP_LEN]，残差流缩小 RESIDUAL_SCALE 倍防 FP16 溢出
        x = (self.embed_tokens(input_ids) * RESIDUAL_SCALE).transpose(1, 2).unsqueeze(2)
        return self.run_layers(x, position_ids, write_mask, keep_mask, causal_mask)


class ANEStatefulPart2(ANEStatefulPartBase):
    def __init__(self, hf_model):
        super().__init__(hf_model.config, hf_model.model.layers[SPLIT_LAYER:])
        self.norm = RMSNorm4D(hf_model.model.norm.weight, hf_model.config.rms_norm_eps)

        lm_weight = hf_model.lm_head.weight.detach().clone().float()
        chunk_size = self.vocab_size // LM_HEAD_CHUNKS
        self.lm_head_chunks = nn.ModuleList()
        for i in range(LM_HEAD_CHUNKS):
            conv = nn.Conv2d(self.hidden_size, chunk_size, kernel_size=1, bias=False)
            with torch.no_grad():
                conv.weight.copy_(lm_weight[i * chunk_size : (i + 1) * chunk_size].view(chunk_size, self.hidden_size, 1, 1))
            self.lm_head_chunks.append(conv)

    def forward(self, hidden_states, position_ids, write_mask, keep_mask, causal_mask, out_slot):
        # hidden_states: [1, C, 1, STEP_LEN], out_slot: [1] int32 (取哪一个有效槽位输出 logits，范围 0..STEP_LEN-1)
        x = self.run_layers(hidden_states, position_ids, write_mask, keep_mask, causal_mask)
        x = self.norm(x)  # [1, C, 1, STEP_LEN]
        # 全部 STEP_LEN=4 个槽位一起过 1x1 Conv2d lm_head，让 lm_head 也 100% 满足 seq=4 上 ANE！
        logit_chunks = [head(x) for head in self.lm_head_chunks]  # 16 × [1, 9496, 1, 4]
        all_logits = torch.cat(logit_chunks, dim=1)               # [1, 151936, 1, 4]
        selected = all_logits.index_select(3, out_slot).view(1, self.vocab_size)
        return selected


def make_step_masks(start_pos: int, valid_count: int):
    """为从 start_pos 开始的 valid_count (1..STEP_LEN) 个真实 token 构造静态掩码"""
    pos_ids = [min(start_pos + i, MAX_SEQ_LEN - 1) for i in range(STEP_LEN)]
    write_mask = np.zeros((1, 1, MAX_SEQ_LEN, STEP_LEN), dtype=np.float32)
    keep_mask = np.ones((1, 1, MAX_SEQ_LEN, 1), dtype=np.float32)
    causal_mask = np.full((1, 1, STEP_LEN, MAX_SEQ_LEN), -1e4, dtype=np.float32)

    for i in range(valid_count):
        p = start_pos + i
        write_mask[0, 0, p, i] = 1.0
        keep_mask[0, 0, p, 0] = 0.0
        causal_mask[0, 0, i, : p + 1] = 0.0
    # 无效填充槽位也给位置 0 置 0.0 避免 softmax(-1e4 全相等) 出现精度噪声
    for i in range(valid_count, STEP_LEN):
        causal_mask[0, 0, i, 0] = 0.0

    return (
        np.array(pos_ids, dtype=np.int32),
        write_mask,
        keep_mask,
        causal_mask,
        np.array([valid_count - 1], dtype=np.int32),
    )


def verify_equivalence(hf_model, part1: ANEStatefulPart1, part2: ANEStatefulPart2, tokenizer) -> None:
    print("==> 校验 STEP=4 Stateful ANE 分片与原版 HuggingFace 输出一致性...")
    ids = tokenizer.encode("你好，苹果芯片", add_special_tokens=False)
    with torch.no_grad():
        hf_logits = hf_model(torch.tensor([ids], dtype=torch.long)).logits[0, -1]
        part1.reset_caches()
        part2.reset_caches()
        last_logits = None
        pos = 0
        while pos < len(ids):
            chunk = ids[pos : pos + STEP_LEN]
            valid = len(chunk)
            padded = chunk + [0] * (STEP_LEN - valid)
            pos_ids, wm, km, cm, out_slot = make_step_masks(pos, valid)
            h = part1(
                torch.tensor([padded], dtype=torch.int32),
                torch.tensor(pos_ids, dtype=torch.int32),
                torch.tensor(wm),
                torch.tensor(km),
                torch.tensor(cm),
            )
            last_logits = part2(
                h,
                torch.tensor(pos_ids, dtype=torch.int32),
                torch.tensor(wm),
                torch.tensor(km),
                torch.tensor(cm),
                torch.tensor(out_slot, dtype=torch.int32),
            )[0]
            pos += valid

    max_diff = (hf_logits - last_logits).abs().max().item()
    assert int(hf_logits.argmax()) == int(last_logits.argmax()) and max_diff < 1e-2
    print(f"    校验通过！Max Abs Diff: {max_diff:.6f} | Top1: {int(last_logits.argmax())} ({tokenizer.decode([int(last_logits.argmax())])!r})")
    part1.reset_caches()
    part2.reset_caches()


def convert_and_quantize_int8(module: ANEStatefulPartBase, dummy_inputs, ct_inputs, ct_outputs, out_path: Path) -> None:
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

    # INT8 per-channel 权重量化：精度几乎无损 + ANE 100% 原生支持 + 压缩极快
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
    print(f"==> 已导出 (INT8 满血 ANE 版): {out_path.name} ({size_mb:.1f} MB)")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    model_dir = root / "models" / "Qwen3-0.6B"
    res_dir = root / "iPhoneComputeBench" / "Resources"
    res_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_dir / "tokenizer.json", res_dir / "qwen3_tokenizer.json")

    print("==> 加载 HuggingFace Qwen3-0.6B (FP32)...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    hf_model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()

    part1 = ANEStatefulPart1(hf_model).eval()
    part2 = ANEStatefulPart2(hf_model).eval()

    verify_equivalence(hf_model, part1, part2, tokenizer)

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

    print("==> [1/2] 导出 Qwen3_Part1 (1x1 Conv2d + INT8 + STEP=4 Stateful)...")
    convert_and_quantize_int8(
        part1,
        (torch.zeros(1, STEP_LEN, dtype=torch.int32), t_pos, t_wm, t_km, t_cm),
        [ct.TensorType(name="input_ids", shape=(1, STEP_LEN), dtype=np.int32)] + common_ct_inputs,
        [ct.TensorType(name="hidden_states", dtype=np.float16)],
        res_dir / "Qwen3_Part1.mlpackage",
    )

    print("==> [2/2] 导出 Qwen3_Part2 (1x1 Conv2d + INT8 + STEP=4 Stateful)...")
    convert_and_quantize_int8(
        part2,
        (torch.zeros(1, part2.hidden_size, 1, STEP_LEN, dtype=torch.float32), t_pos, t_wm, t_km, t_cm, t_slot),
        [ct.TensorType(name="hidden_states", shape=(1, part2.hidden_size, 1, STEP_LEN), dtype=np.float16)]
        + common_ct_inputs
        + [ct.TensorType(name="out_slot", shape=(1,), dtype=np.int32)],
        [ct.TensorType(name="logits", dtype=np.float32)],
        res_dir / "Qwen3_Part2.mlpackage",
    )


if __name__ == "__main__":
    main()
