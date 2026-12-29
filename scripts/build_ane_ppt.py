#!/usr/bin/env python3
"""
生成《Core ML 与 ANE (NPU) 调度机制及实测验证》9 页 16:9 高质量可编辑 PowerPoint (.pptx)。
基于真实实验数据与 iPhoneComputeBench 工程实践，采用 Apple 技术汇报视觉风格。
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# 配置中文字体（macOS PingFang SC）
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 语义配色
C_DARK_BG   = RGBColor(0x0F, 0x17, 0x2A)  # 封面深色
C_LIGHT_BG  = RGBColor(0xF8, 0xFA, 0xFC)  # 内容页浅灰白
C_WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
C_BORDER    = RGBColor(0xE2, 0xE8, 0xF0)
C_TEXT      = RGBColor(0x0F, 0x17, 0x2A)
C_SUBTEXT   = RGBColor(0x47, 0x55, 0x69)
C_MUTED     = RGBColor(0x94, 0xA3, 0xB8)

C_ANE       = RGBColor(0x16, 0xA3, 0x4A)  # 翡翠绿 ANE
C_ANE_BG    = RGBColor(0xEC, 0xFD, 0xF5)
C_GPU       = RGBColor(0x25, 0x63, 0xEB)  # 科技蓝 GPU
C_GPU_BG    = RGBColor(0xEF, 0xF6, 0xFF)
C_CPU       = RGBColor(0xEA, 0x58, 0x0C)  # 活力橙 CPU
C_CPU_BG    = RGBColor(0xFF, 0xF7, 0xED)
C_RED       = RGBColor(0xDC, 0x26, 0x26)  # 警告红
C_RED_BG    = RGBColor(0xFE, 0xF2, 0xF2)
C_PURPLE    = RGBColor(0x7C, 0x3A, 0xED)

FONT_CN = "PingFang SC"
FONT_MONO = "Menlo"


def generate_charts(chart_dir: Path) -> tuple[Path, Path]:
    chart_dir.mkdir(parents=True, exist_ok=True)

    # 图表 1：控制变量实验（不同量化/写法 × seq=1 vs seq=64 的 ANE 占比）
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=300)
    labels = [
        "Linear + INT4分组\n(seq=1 / seq=64)",
        "Conv1x1 + INT4分组\n(seq=1 / seq=64)",
        "Conv1x1 + FP16\n(seq=1)",
        "Conv1x1 + INT8 / 4-bit LUT\n(seq=1)",
        "Conv1x1 + FP16\n(seq=64 批量)",
        "Conv1x1 + INT8 / 4-bit LUT\n(seq=64 批量)",
    ]
    ane_vals = [0, 0, 0, 0, 100, 100]
    cpu_vals = [100, 100, 100, 100, 0, 0]
    y = np.arange(len(labels))

    ax.barh(y, ane_vals, height=0.58, color="#16A34A", label="ANE (NPU)")
    ax.barh(y, cpu_vals, left=ane_vals, height=0.58, color="#EA580C", alpha=0.88, label="CPU 回退")

    for i, (a, c) in enumerate(zip(ane_vals, cpu_vals)):
        if a > 0:
            ax.text(50, i, "100% ANE", va="center", ha="center", color="white", fontsize=10, fontweight="bold")
        else:
            ax.text(50, i, "100% CPU 回退", va="center", ha="center", color="white", fontsize=10, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5, color="#1E293B")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("MLComputePlan 算力调度占比 (%)", fontsize=9.5, color="#475569")
    ax.set_title("控制变量实测：写法 × 量化格式 × 序列长度", fontsize=11.5, fontweight="bold", color="#0F172A", pad=26)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=9)
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    c1 = chart_dir / "chart_ablation.png"
    plt.savefig(c1, dpi=300)
    plt.close(fig)

    # 图表 2：Qwen3-0.6B 改造前后 ANE 占比对比
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=300)
    categories = ["全部 212 个\n权重层上 ANE", "Part 1 整体\n算子 ANE 占比", "Part 2 整体\n算力 ANE 占比"]
    before = [0.0, 56.7, 25.3]
    after  = [100.0, 89.7, 99.7]
    x = np.arange(len(categories))
    width = 0.34

    b1 = ax.bar(x - width / 2, before, width, label="改造前 (Linear + INT4分组 + seq=1)", color="#FB923C")
    b2 = ax.bar(x + width / 2, after,  width, label="改造后 (Conv1x1 + 4-bit LUT + seq=64)", color="#16A34A")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 2.0,
                f"{h:.1f}%",
                ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F172A"
            )

    ax.set_ylim(0, 115)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.5, color="#1E293B")
    ax.set_ylabel("ANE 调度占比 (%)", fontsize=9.5, color="#475569")
    ax.set_title("Qwen3-0.6B Core ML 改造前后 ANE 占比对比", fontsize=11.5, fontweight="bold", color="#0F172A", pad=44)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, frameon=False, fontsize=8.5)
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    c2 = chart_dir / "chart_before_after.png"
    plt.savefig(c2, dpi=300)
    plt.close(fig)

    return c1, c2


def set_slide_bg(slide, color: RGBColor):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str, page_num: int, total_pages: int):
    set_slide_bg(slide, C_LIGHT_BG)
    # 顶部细彩条（绿蓝橙三色呼应 ANE / GPU / CPU）
    for idx, col in enumerate([C_ANE, C_GPU, C_CPU]):
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(idx * 4.444), Inches(0), Inches(4.445), Inches(0.07))
        bar.fill.solid()
        bar.fill.fore_color.rgb = col
        bar.line.fill.background()

    # 标题
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.28), Inches(11.6), Inches(0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_CN
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = C_TEXT

    # 副标题
    sb = slide.shapes.add_textbox(Inches(0.6), Inches(0.84), Inches(11.6), Inches(0.35))
    stf = sb.text_frame
    stf.word_wrap = True
    stf.margin_left = stf.margin_top = stf.margin_right = stf.margin_bottom = 0
    sp = stf.paragraphs[0]
    sp.text = subtitle
    sp.font.name = FONT_CN
    sp.font.size = Pt(13)
    sp.font.color.rgb = C_SUBTEXT

    # 页脚
    fb = slide.shapes.add_textbox(Inches(0.6), Inches(7.12), Inches(10.0), Inches(0.28))
    ftf = fb.text_frame
    ftf.margin_left = ftf.margin_top = ftf.margin_right = ftf.margin_bottom = 0
    fp = ftf.paragraphs[0]
    fp.text = "Core ML & Apple Neural Engine (ANE) 调度机制与端侧实测专题"
    fp.font.name = FONT_CN
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = C_MUTED

    pb = slide.shapes.add_textbox(Inches(11.6), Inches(7.12), Inches(1.13), Inches(0.28))
    ptf = pb.text_frame
    ptf.margin_left = ptf.margin_top = ptf.margin_right = ptf.margin_bottom = 0
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pp.text = f"{page_num} / {total_pages}"
    pp.font.name = FONT_CN
    pp.font.size = Pt(9.5)
    pp.font.color.rgb = C_MUTED


def add_card(slide, left, top, width, height, fill_color=C_WHITE, border_color=C_BORDER, accent_color=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.adjustments[0] = 0.04
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(1.0)

    if accent_color is not None:
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left + 0.02), Inches(top + 0.14), Inches(0.08), Inches(height - 0.28))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_color
        bar.line.fill.background()
    return shape


def add_bullets(slide, left, top, width, height, title, items, title_color=C_TEXT, font_size=12.5, title_size=15):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    first = True
    if title:
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = FONT_CN
        p.font.size = Pt(title_size)
        p.font.bold = True
        p.font.color.rgb = title_color
        p.space_after = Pt(6)
        first = False

    for item in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(5)
        if isinstance(item, tuple):
            lead, body = item
            r1 = p.add_run()
            r1.text = "• " + lead
            r1.font.name = FONT_CN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = C_TEXT
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_CN
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = C_SUBTEXT
        else:
            p.text = "• " + item
            p.font.name = FONT_CN
            p.font.size = Pt(font_size)
            p.font.color.rgb = C_SUBTEXT


def style_table_cell(cell, text, bold=False, color=C_TEXT, bg=None, size=11.5, align=PP_ALIGN.LEFT):
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.1)
    cell.margin_right = Inches(0.1)
    cell.margin_top = Inches(0.06)
    cell.margin_bottom = Inches(0.06)
    if bg is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    p.text = text
    p.font.name = FONT_CN
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color


def build_presentation(out_path: Path, chart1: Path, chart2: Path):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total_pages = 9

    # =========================================================================
    # Slide 1: 封面
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, C_DARK_BG)

    # 左侧三色光柱
    for idx, (col, h) in enumerate([(C_ANE, 3.8), (C_GPU, 2.7), (C_CPU, 1.7)]):
        bar = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.75 + idx * 0.22), Inches(1.85), Inches(0.12), Inches(h))
        bar.fill.solid()
        bar.fill.fore_color.rgb = col
        bar.line.fill.background()

    # 标签
    badge = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.75), Inches(1.85), Inches(4.0), Inches(0.44))
    badge.adjustments[0] = 0.45
    badge.fill.solid()
    badge.fill.fore_color.rgb = RGBColor(0x1E, 0x29, 0x3B)
    badge.line.color.rgb = C_ANE
    btf = badge.text_frame
    bp = btf.paragraphs[0]
    bp.alignment = PP_ALIGN.CENTER
    bp.text = "iPhone 端侧推理 · 硬件调度实测专题"
    bp.font.name = FONT_CN
    bp.font.size = Pt(12)
    bp.font.bold = True
    bp.font.color.rgb = RGBColor(0x4A, 0xDE, 0x80)

    # 主标题
    tb = s1.shapes.add_textbox(Inches(1.75), Inches(2.5), Inches(10.5), Inches(1.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Core ML 是否使用 ANE (NPU)\n的判定机制与端侧实测验证"
    p.font.name = FONT_CN
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = C_WHITE
    p.line_spacing = 1.2

    # 副标题
    sb = s1.shapes.add_textbox(Inches(1.75), Inches(4.45), Inches(10.0), Inches(0.9))
    stf = sb.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.text = "从 computeUnits 误区、Cost Model 三关判定，到 Qwen3-0.6B 从 15% 调优至 90%+ 满血 ANE 的完整拆解"
    sp.font.name = FONT_CN
    sp.font.size = Pt(16)
    sp.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # 底部标签块
    chips = [
        ("ANE (NPU)", C_ANE),
        ("GPU (Metal)", C_GPU),
        ("CPU (AMX)", C_CPU),
        ("国行 iPhone 16 Pro 离线实测", RGBColor(0x64, 0x74, 0x8B)),
    ]
    x_pos = 1.75
    for text, col in chips:
        w = 2.05 if len(text) < 12 else 3.2
        c = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x_pos), Inches(5.85), Inches(w), Inches(0.45))
        c.adjustments[0] = 0.25
        c.fill.solid()
        c.fill.fore_color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        c.line.color.rgb = col
        ctf = c.text_frame
        cp = ctf.paragraphs[0]
        cp.alignment = PP_ALIGN.CENTER
        cp.text = text
        cp.font.name = FONT_CN
        cp.font.size = Pt(11.5)
        cp.font.bold = True
        cp.font.color.rgb = C_WHITE
        x_pos += w + 0.2

    # =========================================================================
    # Slide 2: iPhone 端侧推理技术路线对比（含国行限制）
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "一页看懂：iPhone 端侧推理的技术路线与国行适配",
               "为什么验证 CPU / GPU / ANE 三端调度必须以 Core ML 为核心，辅以 Metal 底层实锤", 2, total_pages)

    rows, cols = 5, 6
    tbl_shape = s2.shapes.add_table(rows, cols, Inches(0.6), Inches(1.4), Inches(12.13), Inches(3.85))
    tbl = tbl_shape.table
    col_widths = [2.45, 1.35, 1.1, 1.1, 1.35, 4.78]
    for i, w in enumerate(col_widths):
        tbl.columns[i].width = Inches(w)

    headers = ["技术路线", "国行可用", "CPU", "GPU", "NPU (ANE)", "能否指定 & 验证跑在哪个硬件上"]
    for c_idx, h in enumerate(headers):
        style_table_cell(tbl.cell(0, c_idx), h, bold=True, color=C_WHITE, bg=C_DARK_BG, size=12,
                         align=PP_ALIGN.CENTER if 1 <= c_idx <= 4 else PP_ALIGN.LEFT)

    data = [
        ("Apple Core ML\n(原生首选)", "✅ 完全可用", "✅", "✅", "✅",
         "支持 computeUnits 切换三端；iOS 17.4+ 用 MLComputePlan 查逐算子硬件归属 + Instruments 实锤"),
        ("Metal / MPS +\nAccelerate", "✅ 完全可用", "✅", "✅", "❌ 不支持",
         "零黑盒、零回退；Metal 可直接读 MTLCommandBuffer 芯片级 GPU 硬件时间戳，但无法调用 ANE"),
        ("跨平台框架\n(ORT / LiteRT / MNN)", "✅ 完全可用", "✅", "✅", "✅ 经CoreML",
         "底层调用 ANE 依然桥接 Core ML Delegate；通过算子分区日志 + Instruments 验证"),
        ("Foundation Models\n(Apple Intelligence)", "⚠️ 国行受限", "黑盒", "黑盒", "黑盒",
         "系统级托管黑盒，无 computeUnits 选项，不可指定硬件；且强依赖国行未全面开放的 Apple Intelligence"),
    ]
    for r_idx, row_vals in enumerate(data, start=1):
        bg = C_ANE_BG if r_idx == 1 else (C_RED_BG if r_idx == 4 else C_WHITE)
        for c_idx, val in enumerate(row_vals):
            col = C_ANE if (r_idx == 1 and c_idx in (0, 1, 4)) else (C_RED if (r_idx == 4 and c_idx in (1, 5)) else C_TEXT)
            style_table_cell(tbl.cell(r_idx, c_idx), val, bold=(c_idx == 0), color=col, bg=bg, size=11.5,
                             align=PP_ALIGN.CENTER if 1 <= c_idx <= 4 else PP_ALIGN.LEFT)

    # 底部结论卡片
    add_card(s2, 0.6, 5.55, 12.13, 1.3, fill_color=C_WHITE, accent_color=C_ANE)
    add_bullets(s2, 0.9, 5.7, 11.6, 1.05, "核心选型结论（针对国行 iPhone）", [
        ("主方案用 Core ML：", "纯本地离线、完全不受国行 Apple Intelligence 限制，是 Apple 官方唯一开放且稳定支持 ANE 的公开途径。"),
        ("补充实锤用 Metal：", "当需要 100% 排除调度黑盒、读取 GPU 芯片真实执行耗时（gpuEndTime - gpuStartTime）时，用 Metal + Accelerate 交叉验证。"),
    ], title_color=C_ANE, font_size=12.5, title_size=14.5)

    # =========================================================================
    # Slide 3: 核心误区 —— 为什么写了 .cpuAndNeuralEngine 还是跑在 CPU 上？
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "核心误区：为什么写了 .cpuAndNeuralEngine 仍会回退 CPU？",
               "Core ML 官方没有 .neuralEngineOnly 选项，指定 ANE 只是“允许并优先”，而非“强制不回退”", 3, total_pages)

    # 左：代码与 4 个枚举
    add_card(s3, 0.6, 1.4, 5.8, 5.45, fill_color=C_WHITE, accent_color=C_GPU)
    add_bullets(s3, 0.9, 1.58, 5.2, 1.55, "Swift 代码中如何指定计算单元", [
        ("API 入口：", "通过 MLModelConfiguration().computeUnits 控制。"),
        ("没有 aneOnly：", "Apple 官方仅提供以下 4 个枚举值，CPU 永远作为兜底。"),
    ], title_color=C_GPU, font_size=12.5, title_size=15)

    # 代码框
    code_box = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.9), Inches(2.95), Inches(5.2), Inches(1.25))
    code_box.adjustments[0] = 0.08
    code_box.fill.solid()
    code_box.fill.fore_color.rgb = C_DARK_BG
    code_box.line.fill.background()
    ctf = code_box.text_frame
    ctf.word_wrap = True
    ctf.margin_left = Inches(0.18)
    ctf.margin_top = Inches(0.14)
    cp = ctf.paragraphs[0]
    cp.text = "let config = MLModelConfiguration()\nconfig.computeUnits = .cpuAndNeuralEngine\nlet model = try await MLModel.load(contentsOf: url, configuration: config)"
    cp.font.name = FONT_MONO
    cp.font.size = Pt(10.5)
    cp.font.color.rgb = RGBColor(0x86, 0xEF, 0xAC)

    # 4 个枚举说明
    enums = [
        (".cpuOnly", "100% 强制只跑 CPU（含 AMX 矩阵协处理器）", C_CPU),
        (".cpuAndGPU", "禁用 ANE；优先 GPU，不支持算子回退 CPU", C_GPU),
        (".cpuAndNeuralEngine", "禁用 GPU；优先 ANE，不支持/不划算算子回退 CPU", C_ANE),
        (".all", "系统自动调度（通常优先 ANE，再 GPU / CPU）", C_PURPLE),
    ]
    ey = 4.42
    for ename, edesc, ecol in enums:
        pill = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.9), Inches(ey), Inches(1.95), Inches(0.42))
        pill.adjustments[0] = 0.25
        pill.fill.solid()
        pill.fill.fore_color.rgb = ecol
        pill.line.fill.background()
        ptf = pill.text_frame
        pp = ptf.paragraphs[0]
        pp.alignment = PP_ALIGN.CENTER
        pp.text = ename
        pp.font.name = FONT_MONO
        pp.font.size = Pt(9.5)
        pp.font.bold = True
        pp.font.color.rgb = C_WHITE

        dt = s3.shapes.add_textbox(Inches(2.98), Inches(ey + 0.04), Inches(3.2), Inches(0.38))
        dtf = dt.text_frame
        dtf.word_wrap = True
        dtf.margin_left = dtf.margin_top = 0
        dp = dtf.paragraphs[0]
        dp.text = edesc
        dp.font.name = FONT_CN
        dp.font.size = Pt(11)
        dp.font.color.rgb = C_SUBTEXT
        ey += 0.56

    # 右：为什么苹果不给 neuralEngineOnly + 静默回退陷阱
    add_card(s3, 6.7, 1.4, 6.03, 2.55, fill_color=C_WHITE, accent_color=C_ANE)
    add_bullets(s3, 7.0, 1.58, 5.45, 2.2, "为什么苹果不提供 .neuralEngineOnly？", [
        ("ANE 不是通用处理器：", "它是专攻 4D 卷积与稠密矩阵乘的张量加速器。"),
        ("边缘算子必须由 CPU 兜底：", "像大模型入口的整型查表（Embedding gather）、类型转换（cast）等，ANE 硬件本身不做，强行 aneOnly 会直接无法运行。"),
    ], title_color=C_ANE, font_size=12.5, title_size=15)

    add_card(s3, 6.7, 4.2, 6.03, 2.65, fill_color=C_CPU_BG, border_color=C_CPU, accent_color=C_CPU)
    add_bullets(s3, 7.0, 4.38, 5.45, 2.35, "最大工程陷阱：静默回退（Silent Fallback）", [
        ("不报错、不警告：", "即使你写了 .cpuAndNeuralEngine，只要模型结构、量化格式或输入形状不合 ANE 胃口，Core ML 会悄无声息把核心算子退回 CPU。"),
        ("真实案例：", "我们在 Qwen3-0.6B 初版中，明明指定了 .cpuAndNeuralEngine，结果 212 个线性层竟然 100% 全部掉到了 CPU 上！"),
    ], title_color=C_CPU, font_size=12.5, title_size=15)

    # =========================================================================
    # Slide 4: 底层揭秘 —— Core ML 判定 ANE vs CPU 的三道关卡
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "底层揭秘：Core ML 判定 ANE vs CPU 的三道关卡",
               "模型加载构建执行计划时，每个算子必须连过「硬门槛 → 代价模型 → 子图合并」三关才能真正上 ANE", 4, total_pages)

    stages = [
        ("第一关 · 硬门槛", "ANE 硬件能不能跑？", C_GPU, C_GPU_BG, [
            ("算子支持度：", "不支持整型查表 gather、复杂控制流等非张量算子。"),
            ("精度与量化：", "原生主力 FP16；支持 INT8 per-channel、4-bit LUT 查表；FP32 主体与部分分组量化不友好。"),
            ("形状与规模限制：", "张量维度 ≤ 4D（5D 易失败/回退）；单维 ≤ 16,384；单图体积与 State 数量均有上限。"),
        ]),
        ("第二关 · 代价模型", "送去 ANE 划不划算？（最关键）", C_ANE, C_ANE_BG, [
            ("公式：", "总耗时 = ANE 计算耗时 + 数据搬运与调度开销。"),
            ("高铁 vs 电动车类比：", "ANE 是高铁，CPU 是门口电动车。只送 1 个字（seq=1），进站检票比骑电动车还慢，系统直接判给 CPU！"),
            ("批量反转：", "一次送 64 个字（seq=64）或 224×224 图像卷积，权重高频复用，高铁瞬间碾压电动车，直接判给 ANE。"),
        ]),
        ("第三关 · 子图合并", "避免 CPU ↔ ANE 来回折腾", C_CPU, C_CPU_BG, [
            ("减少上下文切换：", "若一个小算子（如 add / silu）前后全是 CPU 算子，单独搬去 ANE 再搬回反而更慢，会被顺手留在 CPU。"),
            ("防止图被拦腰斩断：", "一大段 ANE 网络中间若夹杂不支持算子，会被拆成 ANE → CPU → ANE，显著拖慢整体吞吐。"),
            ("自查技巧：", "在 MLComputePlan 明细里，若『支持 ANE』却判给 CPU，就是卡在了第二或第三关。"),
        ]),
    ]

    for i, (st_title, st_sub, col, bg, bullets) in enumerate(stages):
        left = 0.6 + i * 4.14
        add_card(s4, left, 1.4, 3.85, 5.45, fill_color=C_WHITE, border_color=col)
        # 顶部色块头
        hdr = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(1.4), Inches(3.85), Inches(0.95))
        hdr.adjustments[0] = 0.08
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = col
        hdr.line.fill.background()
        htf = hdr.text_frame
        htf.margin_left = Inches(0.2)
        htf.margin_top = Inches(0.14)
        hp1 = htf.paragraphs[0]
        hp1.text = st_title
        hp1.font.name = FONT_CN
        hp1.font.size = Pt(16)
        hp1.font.bold = True
        hp1.font.color.rgb = C_WHITE
        hp2 = htf.add_paragraph()
        hp2.text = st_sub
        hp2.font.name = FONT_CN
        hp2.font.size = Pt(11.5)
        hp2.font.color.rgb = RGBColor(0xF1, 0xF5, 0xF9)

        add_bullets(s4, left + 0.2, 2.55, 3.45, 4.1, None, bullets, font_size=12)

        # 关卡间箭头
        if i < 2:
            arr = s4.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left + 3.91), Inches(3.85), Inches(0.18), Inches(0.35))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_MUTED
            arr.line.fill.background()

    # =========================================================================
    # Slide 5: 核心实证 —— 控制变量实验数据
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "核心实证：决定能否上 ANE 的两个关键变量",
               "基于 Core ML MLComputePlan 对 1024→3072→1024 标准 FFN 层的控制变量实测", 5, total_pages)

    # 左：高清实验柱状图
    add_card(s5, 0.6, 1.4, 6.75, 5.45, fill_color=C_WHITE)
    s5.shapes.add_picture(str(chart1), Inches(0.75), Inches(1.65), width=Inches(6.45))

    # 右：两个破除误区的核心发现
    add_card(s5, 7.6, 1.4, 5.13, 2.58, fill_color=C_ANE_BG, border_color=C_ANE, accent_color=C_ANE)
    add_bullets(s5, 7.88, 1.56, 4.65, 2.28, "发现 1：不是 4-bit 不能跑 ANE", [
        ("格式决定生死：", "同样是 4-bit 压缩，INT4 linear per-block（分组线性量化）在 seq=1 和 seq=64 下全被判给 CPU（0% ANE）。"),
        ("苹果原生格式：", "换成 4-bit LUT Palettization（查表量化）或 INT8 per-channel，在 seq=64 下直接飙升至 100% ANE！"),
    ], title_color=C_ANE, font_size=12, title_size=14.5)

    add_card(s5, 7.6, 4.22, 5.13, 2.63, fill_color=C_CPU_BG, border_color=C_CPU, accent_color=C_CPU)
    add_bullets(s5, 7.88, 4.38, 4.65, 2.35, "发现 2：光换满血 INT8/FP16 还不够", [
        ("单字输入全军覆没：", "只要序列长度 seq=1（单 token 向量乘），哪怕是满血 FP16 或 INT8，Core ML 代价模型依然 100% 判给 CPU。"),
        ("必须双条件同时满足：", "① 苹果认可的压缩格式（4-bit LUT / INT8 / FP16） + ② 1×1 Conv2d 批量形状（seq ≥ 16/64），缺一不可！"),
    ], title_color=C_CPU, font_size=12, title_size=14.5)

    # =========================================================================
    # Slide 6: 实战调优 —— Qwen3-0.6B 从 15% 到 90%+ 满血 ANE
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "实战调优：Qwen3-0.6B 从 15% 到 90%+ 满血 ANE",
               "将全部 212 个权重层从 0% ANE 拉满到 100% ANE 的 5 项工程改造", 6, total_pages)

    # 左：改造前后柱状图
    add_card(s6, 0.6, 1.4, 6.45, 5.45, fill_color=C_WHITE)
    s6.shapes.add_picture(str(chart2), Inches(0.72), Inches(1.75), width=Inches(6.2))

    # 右：5 项改造清单
    add_card(s6, 7.3, 1.4, 5.43, 5.45, fill_color=C_WHITE, accent_color=C_ANE)
    add_bullets(s6, 7.6, 1.58, 4.9, 5.1, "5 项核心 ANE 适配改造", [
        ("1. Linear → 4D 1×1 Conv2d：", "全部 Q/K/V/O 与 SwiGLU MLP 改写为 4D NCHW [1, C, 1, S]，迎合 ANE 原生硬件布局。"),
        ("2. INT4 分组 → 4-bit LUT 查表：", "采用 Core ML palettize_weights(nbits=4)，兼顾小体积与 ANE 原生硬解加速。"),
        ("3. 单步 seq=1 → 批量 seq=64：", "突破 Cost Model 阈值，让 212 个权重层全部进入 ANE 高吞吐区。"),
        ("4. 15 万词表 lm_head 切 16 块：", "151,936 拆成 16×9,496（<16,384 上限），全部 16 块 lm_head 成功上 ANE。"),
        ("5. 28 层拆为 14+14 两段分片：", "规避 ANE 单图编译大小与 State 数量上限（彻底消除 error code -14）。"),
    ], title_color=C_ANE, font_size=12, title_size=15)

    # =========================================================================
    # Slide 7: 如何验证模型到底跑在哪个硬件上？（三层验证体系）
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "如何验证模型到底跑在 ANE / GPU / CPU 上？",
               "iOS 沙盒没有公开 ANE 实时功耗接口，推荐采用「静态计划 + 运行指标 + 外部实锤」三层交叉验证", 7, total_pages)

    layers = [
        ("L1 · App 内静态计划验证", "iOS 17.4+ 官方 MLComputePlan API", C_ANE, [
            ("算子级归属：", "运行时直接查询每个算子的 preferredComputeDevice（ANE / GPU / CPU）与 supportedComputeDevices。"),
            ("精准定位回退：", "一眼看出是哪一层算子掉到了 CPU，以及 ANE 承担的算子/算力占比。"),
            ("局限：", "反映编译器规划的执行计划，适合与 L2/L3 交叉印证。"),
        ]),
        ("L2 · App 内运行期指标印证", "实时进程 CPU 占用 + 延迟梯度 + 误差", C_GPU, [
            ("进程 CPU 占用率：", "通过 Mach thread_info 每 15ms 采样；跑 CPU 时多核飙至 200%~500%，卸载到 ANE/GPU 后显著下降。"),
            ("性能梯度对比：", "同一模型切三端测 Avg/P50/P95 延迟与 tok/s，观察硬件加速比。"),
            ("输出一致性校验：", "比对三端 Top-1 与 Max Abs Diff，确保三端算的是同一份结果。"),
        ]),
        ("L3 · 100% 硬件级实锤", "Xcode Instruments + Metal 硬件时间戳", C_CPU, [
            ("Core ML Instrument：", "Xcode 按 Cmd+I 录制，时间轴直接画出 ANE Eval、GPU、CPU 三条真实硬件轨道，Apple 官方最终实锤。"),
            ("Metal 芯片时间戳：", "绕过 Core ML 黑盒，直接读取 MTLCommandBuffer.gpuStartTime / gpuEndTime 拿到 GPU 芯片真实耗时。"),
        ]),
    ]

    for i, (lt, ls, col, items) in enumerate(layers):
        top = 1.4 + i * 1.86
        add_card(s7, 0.6, top, 12.13, 1.66, fill_color=C_WHITE, accent_color=col)
        # 左侧标题块
        ltb = s7.shapes.add_textbox(Inches(0.92), Inches(top + 0.28), Inches(3.2), Inches(1.1))
        ltf = ltb.text_frame
        ltf.word_wrap = True
        p1 = ltf.paragraphs[0]
        p1.text = lt
        p1.font.name = FONT_CN
        p1.font.size = Pt(15)
        p1.font.bold = True
        p1.font.color.rgb = col
        p2 = ltf.add_paragraph()
        p2.space_before = Pt(4)
        p2.text = ls
        p2.font.name = FONT_CN
        p2.font.size = Pt(11.5)
        p2.font.color.rgb = C_SUBTEXT

        # 右侧要点
        add_bullets(s7, 4.3, top + 0.16, 8.2, 1.4, None, items, font_size=11.8)

    # =========================================================================
    # Slide 8: 端侧大模型在 iPhone 上的工业级架构建议
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "落地建议：iPhone 端侧大模型的工业级硬件分工",
               "顺应硬件物理特性：让 ANE 干最擅长的算力密集活，让 GPU/CPU 干带宽敏感活", 8, total_pages)

    # 上半部分：两阶段分工卡片
    add_card(s8, 0.6, 1.4, 5.9, 2.55, fill_color=C_ANE_BG, border_color=C_ANE, accent_color=C_ANE)
    add_bullets(s8, 0.9, 1.56, 5.35, 2.25, "Prefill 阶段（一口气读 Prompt）→ 压给 ANE", [
        ("计算特征：", "输入几十到上百个 token（seq=64/128），属于算力密集型。"),
        ("推荐硬件：", "优先 ANE（高铁），1×1 Conv2d + 4-bit LUT 满载运行。"),
        ("核心收益：", "首字延迟（TTFT）极低，且功耗发热远低于 GPU 满载。"),
    ], title_color=C_ANE, font_size=12.5, title_size=15)

    add_card(s8, 6.83, 1.4, 5.9, 2.55, fill_color=C_GPU_BG, border_color=C_GPU, accent_color=C_GPU)
    add_bullets(s8, 7.13, 1.56, 5.35, 2.25, "Decode 阶段（逐字吐回答）→ GPU / CPU 或 Padding", [
        ("计算特征：", "每步仅处理 1 个 token（seq=1），属于内存带宽受限型。"),
        ("推荐硬件：", "优先 Metal GPU（如 MLX / llama.cpp）或 Core ML GPU/CPU。"),
        ("若强制走 ANE：", "需将单步包装为 1×1 Conv2d + 小批量静态填充，以少量算力冗余换取 ANE 调度。"),
    ], title_color=C_GPU, font_size=12.5, title_size=15)

    # 下半部分：5 条 ANE 导出 Checklist
    add_card(s8, 0.6, 4.2, 12.13, 2.65, fill_color=C_WHITE, accent_color=C_DARK_BG)
    add_bullets(s8, 0.9, 4.38, 11.55, 2.35, "Core ML 模型 ANE 适配 5 条黄金 Checklist", [
        ("1. 布局规范：", "全图保持 4D NCHW 张量，用 1×1 Conv2d 替代 3D Linear，彻底消除 5D reshape/expand。"),
        ("2. 量化选型：", "优先 FP16 + 4-bit LUT Palettization 或 INT8 per-channel，避免用 ANE 调度保守的 INT4 block-wise。"),
        ("3. 静态与批量：", "固定输入 Shape，避免动态 RangeDim；LLM Prefill 建议固定 64/128 批量长度以跨过 Cost Model 阈值。"),
        ("4. 维度与分片：", "单维度长度严格 ≤ 16,384（大词表 lm_head 需切块），大模型按层拆分为多段分片控制单图体积与 State 数。"),
        ("5. 必做验证：", "导出后第一时间用 MLComputePlan 检查算子分布，再连真机用 Xcode Instruments 核验 ANE Eval 轨道。"),
    ], title_color=C_TEXT, font_size=12, title_size=14.5)

    # =========================================================================
    # Slide 9: 总结与 Demo 交付
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "总结与 iPhone 真机实测 Demo 交付",
               "已将全部三套验证方案整合为可直接在国行 iPhone 真机运行的 ComputeBench App", 9, total_pages)

    # 顶部 3 个核心总结卡
    summaries = [
        ("01 · 机制认知", "指定 .cpuAndNeuralEngine 只是“禁 GPU、优先 ANE”，能否真上 ANE 取决于硬门槛 + 代价模型 + 子图合并。", C_ANE),
        ("02 · 调优关键", "并非 4-bit 不能上 ANE；必须同时满足『4-bit LUT / INT8 格式』+『1×1 Conv2d 批量输入』才能拉满 ANE。", C_GPU),
        ("03 · 实证闭环", "通过 MLComputePlan + CPU 占用采样 + Instruments / Metal 时间戳，构建可量化的端侧硬件归属验证体系。", C_CPU),
    ]
    for i, (t, desc, col) in enumerate(summaries):
        left = 0.6 + i * 4.14
        add_card(s9, left, 1.4, 3.85, 2.25, fill_color=C_WHITE, accent_color=col)
        tb = s9.shapes.add_textbox(Inches(left + 0.25), Inches(1.58), Inches(3.4), Inches(1.9))
        tf = tb.text_frame
        tf.word_wrap = True
        p1 = tf.paragraphs[0]
        p1.text = t
        p1.font.name = FONT_CN
        p1.font.size = Pt(15.5)
        p1.font.bold = True
        p1.font.color.rgb = col
        p2 = tf.add_paragraph()
        p2.space_before = Pt(8)
        p2.text = desc
        p2.font.name = FONT_CN
        p2.font.size = Pt(12.5)
        p2.font.color.rgb = C_SUBTEXT
        p2.line_spacing = 1.25

    # 底部 Demo 交付框
    add_card(s9, 0.6, 3.95, 12.13, 2.9, fill_color=C_DARK_BG, border_color=C_DARK_BG)
    dt = s9.shapes.add_textbox(Inches(0.95), Inches(4.15), Inches(11.4), Inches(0.45))
    dp = dt.text_frame.paragraphs[0]
    dp.text = "已安装到真机的 ComputeBench 三大实测模块（国行 iPhone 16 Pro 离线可用）"
    dp.font.name = FONT_CN
    dp.font.size = Pt(16)
    dp.font.bold = True
    dp.font.color.rgb = C_WHITE

    mods = [
        ("Tab 1 · 千问 0.6B (ANE 满血)", "14+14 分片 + 1×1 Conv2d + 4-bit LUT\n212 权重层 100% 上 ANE，Part2 达 99.7%", C_ANE),
        ("Tab 2 · Core ML 卷积三端", "FP16 残差卷积网络 BenchConvNet\n一键 CPU / GPU / NPU 对比 + 算子明细", C_GPU),
        ("Tab 3 · Metal GPU 实锤", "MPSMatrixMultiplication vs Accelerate\n直读芯片级 gpuStartTime / gpuEndTime", C_CPU),
    ]
    for i, (mt, md, col) in enumerate(mods):
        left = 0.95 + i * 3.85
        box = s9.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(4.8), Inches(3.6), Inches(1.75))
        box.adjustments[0] = 0.08
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        box.line.color.rgb = col
        btf = box.text_frame
        btf.word_wrap = True
        btf.vertical_anchor = MSO_ANCHOR.TOP
        btf.margin_left = Inches(0.2)
        btf.margin_right = Inches(0.2)
        btf.margin_top = Inches(0.18)
        p1 = btf.paragraphs[0]
        p1.text = mt
        p1.font.name = FONT_CN
        p1.font.size = Pt(13.5)
        p1.font.bold = True
        p1.font.color.rgb = C_WHITE
        p2 = btf.add_paragraph()
        p2.space_before = Pt(8)
        p2.text = md
        p2.font.name = FONT_CN
        p2.font.size = Pt(11.5)
        p2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
        p2.line_spacing = 1.25

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(f"PPT saved to: {out_path}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    charts_dir = root / "docs" / "charts"
    c1, c2 = generate_charts(charts_dir)
    out_pptx = root / "docs" / "CoreML_ANE_调度机制与实测验证.pptx"
    build_presentation(out_pptx, c1, c2)
