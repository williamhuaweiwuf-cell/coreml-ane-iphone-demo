#!/usr/bin/env python3
"""
生成一个 100% ANE (Apple Neural Engine) 友好的 FP16 Core ML 模型 (.mlpackage)。
结构类似轻量级 ResNet（多层 3x3 Conv2d + ReLU + Residual Add + Global AvgPool + 1x1 分类头），
输入: [1, 3, 224, 224] (FP16)
输出: [1, 1000] (FP16)

使用方式 (推荐 uv，无需安装 PyTorch):
    uv run --python 3.12 --with coremltools --with numpy scripts/generate_model.py
"""

from pathlib import Path
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types


def build_ane_friendly_convnet(output_path: Path) -> None:
    rng = np.random.default_rng(seed=42)

    def make_conv_weights(out_c: int, in_c: int, k: int):
        # Kaiming/He 风格初始化，避免数值爆炸或全零
        scale = np.sqrt(2.0 / (in_c * k * k))
        w = (rng.standard_normal((out_c, in_c, k, k)) * scale).astype(np.float16)
        b = np.zeros((out_c,), dtype=np.float16)
        return w, b

    # 预先生成所有层的权重
    stem_w, stem_b = make_conv_weights(64, 3, 3)

    # Stage 1: 64ch, 112x112, 3 个残差块
    s1_blocks = [
        (make_conv_weights(64, 64, 3), make_conv_weights(64, 64, 3))
        for _ in range(3)
    ]

    # Stage 2: 64 -> 128ch, 56x56, 下采样 + 3 个残差块
    s2_down_w, s2_down_b = make_conv_weights(128, 64, 3)
    s2_blocks = [
        (make_conv_weights(128, 128, 3), make_conv_weights(128, 128, 3))
        for _ in range(3)
    ]

    # Stage 3: 128 -> 256ch, 28x28, 下采样 + 2 个残差块
    s3_down_w, s3_down_b = make_conv_weights(256, 128, 3)
    s3_blocks = [
        (make_conv_weights(256, 256, 3), make_conv_weights(256, 256, 3))
        for _ in range(2)
    ]

    # 分类头: 256 -> 1000 (1x1 conv)
    head_w, head_b = make_conv_weights(1000, 256, 1)

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 3, 224, 224), dtype=types.fp16)])
    def prog(image):
        # Stem: 224x224 -> 112x112
        x = mb.conv(
            x=image,
            weight=stem_w,
            bias=stem_b,
            strides=[2, 2],
            pad_type="same",
            name="stem_conv",
        )
        x = mb.relu(x=x, name="stem_relu")

        # Stage 1
        for i, ((w1, b1), (w2, b2)) in enumerate(s1_blocks):
            h = mb.conv(x=x, weight=w1, bias=b1, pad_type="same", name=f"s1_b{i}_conv1")
            h = mb.relu(x=h, name=f"s1_b{i}_relu1")
            h = mb.conv(x=h, weight=w2, bias=b2, pad_type="same", name=f"s1_b{i}_conv2")
            x = mb.add(x=x, y=h, name=f"s1_b{i}_add")
            x = mb.relu(x=x, name=f"s1_b{i}_relu2")

        # Stage 2
        x = mb.conv(
            x=x,
            weight=s2_down_w,
            bias=s2_down_b,
            strides=[2, 2],
            pad_type="same",
            name="s2_down_conv",
        )
        x = mb.relu(x=x, name="s2_down_relu")
        for i, ((w1, b1), (w2, b2)) in enumerate(s2_blocks):
            h = mb.conv(x=x, weight=w1, bias=b1, pad_type="same", name=f"s2_b{i}_conv1")
            h = mb.relu(x=h, name=f"s2_b{i}_relu1")
            h = mb.conv(x=h, weight=w2, bias=b2, pad_type="same", name=f"s2_b{i}_conv2")
            x = mb.add(x=x, y=h, name=f"s2_b{i}_add")
            x = mb.relu(x=x, name=f"s2_b{i}_relu2")

        # Stage 3
        x = mb.conv(
            x=x,
            weight=s3_down_w,
            bias=s3_down_b,
            strides=[2, 2],
            pad_type="same",
            name="s3_down_conv",
        )
        x = mb.relu(x=x, name="s3_down_relu")
        for i, ((w1, b1), (w2, b2)) in enumerate(s3_blocks):
            h = mb.conv(x=x, weight=w1, bias=b1, pad_type="same", name=f"s3_b{i}_conv1")
            h = mb.relu(x=h, name=f"s3_b{i}_relu1")
            h = mb.conv(x=h, weight=w2, bias=b2, pad_type="same", name=f"s3_b{i}_conv2")
            x = mb.add(x=x, y=h, name=f"s3_b{i}_add")
            x = mb.relu(x=x, name=f"s3_b{i}_relu2")

        # Global Average Pooling: [1, 256, 28, 28] -> [1, 256, 1, 1]
        x = mb.reduce_mean(x=x, axes=[2, 3], keep_dims=True, name="global_avg_pool")

        # 1x1 分类头: [1, 256, 1, 1] -> [1, 1000, 1, 1]
        x = mb.conv(x=x, weight=head_w, bias=head_b, pad_type="valid", name="head_conv")

        # Squeeze 为 [1, 1000]
        logits = mb.reshape(x=x, shape=[1, 1000], name="logits")
        return logits

    mlmodel = ct.convert(
        prog,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS17,
    )
    mlmodel.author = "iPhoneComputeBench"
    mlmodel.short_description = "ANE-friendly FP16 Residual ConvNet for CPU/GPU/NPU benchmark"
    mlmodel.version = "1.0"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(output_path))
    print(f"Saved model to: {output_path}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    out = project_root / "iPhoneComputeBench" / "Resources" / "BenchConvNet.mlpackage"
    build_ane_friendly_convnet(out)
