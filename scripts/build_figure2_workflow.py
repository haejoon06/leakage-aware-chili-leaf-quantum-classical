from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    title: str,
    lines: list[str],
    title_color: str = "#1E293B",
    body_color: str = "#334155",
    title_size: float = 10.2,
    body_size: float = 8.4,
    linewidth: float = 1.35,
    linestyle: str = "-",
    rounding: float = 0.014,
    zorder: int = 2,
    header_tag: str | None = None,
    tag_color: str = "#475569",
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)

    cx = x + w / 2.0
    if header_tag:
        ax.text(
            cx,
            y + h * 0.84,
            header_tag,
            ha="center",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color=tag_color,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            y + h * 0.65,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )
        body_y_start = y + h * 0.44
        step = h * 0.145
    else:
        n = len(lines)
        if n == 1:
            ty, by = y + h * 0.64, y + h * 0.31
            step = 0.0
        elif n == 2:
            ty, by = y + h * 0.72, y + h * 0.44
            step = h * 0.21
        else:
            ty, by = y + h * 0.78, y + h * 0.54
            step = h * 0.175
        ax.text(
            cx,
            ty,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )
        body_y_start = by

    for idx, line in enumerate(lines):
        ax.text(
            cx,
            body_y_start - idx * step,
            line,
            ha="center",
            va="center",
            fontsize=body_size,
            color=body_color,
            zorder=zorder + 1,
        )
    return patch


def draw_step_badge(ax, x: float, y: float, w: float, h: float, num: str, label: str):
    badge = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        linewidth=1.1,
        zorder=2,
    )
    ax.add_patch(badge)
    ax.text(
        x + w / 2.0,
        y + h * 0.63,
        num,
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#1E293B",
        zorder=3,
    )
    ax.text(
        x + w / 2.0,
        y + h * 0.28,
        label,
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="bold",
        color="#64748B",
        zorder=3,
    )


def draw_arrow(ax, x0: float, y0: float, x1: float, y1: float, color: str = "#475569", lw: float = 1.4):
    arrow = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.5",
        color=color,
        linewidth=lw,
        zorder=4,
    )
    ax.add_patch(arrow)


def build_figure() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]

    fig, ax = plt.subplots(figsize=(11.6, 8.2))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    bx_x = 0.015
    bx_w = 0.112
    main_x = 0.155
    main_w = 0.830
    main_cx = main_x + main_w / 2.0

    # Stage 01
    y1, h1 = 0.885, 0.088
    draw_step_badge(ax, bx_x, y1 + 0.008, bx_w, h1 - 0.016, "01", "SOURCE DATA")
    draw_box(
        ax, main_x, y1, main_w, h1,
        facecolor="#EFF6FF", edgecolor="#60A5FA",
        title="5,000 source chili-leaf images (Chili Leaf Disease Dataset)",
        lines=["5 balanced classes (1,000/class) | 4,511 JPG, 415 JPEG, 74 PNG decoded to RGB"],
    )

    # Stage 02
    y2, h2 = 0.765, 0.088
    draw_step_badge(ax, bx_x, y2 + 0.008, bx_w, h2 - 0.016, "02", "INTEGRITY")
    draw_box(
        ax, main_x, y2, main_w, h2,
        facecolor="#FEF9C3", edgecolor="#CA8A04",
        title="Label-independent integrity audit & conflict quarantine",
        lines=["SHA-256 exact identity (694 groups) | 64-bit pHash Hamming \u2264 4 (815 near groups) | 3,799 clean images"],
    )
    draw_arrow(ax, main_cx, y1, main_cx, y2 + h2)

    # Stage 03
    y3, h3 = 0.645, 0.088
    draw_step_badge(ax, bx_x, y3 + 0.008, bx_w, h3 - 0.016, "03", "LOCKED SPLIT")
    draw_box(
        ax, main_x, y3, main_w, h3,
        facecolor="#ECFDF5", edgecolor="#34D399",
        title="Near-style-grouped principal split (zero atomic-group overlap)",
        lines=["2,638 train  |  584 validation  |  577 locked test  (+ 5,000-image split ablation manifests)"],
    )
    draw_arrow(ax, main_cx, y2, main_cx, y3 + h3)

    # Stage 04
    y4, h4 = 0.525, 0.088
    draw_step_badge(ax, bx_x, y4 + 0.008, bx_w, h4 - 0.016, "04", "FEATURES")
    draw_box(
        ax, main_x, y4, main_w, h4,
        facecolor="#F1F5F9", edgecolor="#64748B",
        title="Frozen DINOv2 ViT-S/14 visual feature bank",
        lines=["One-pass inference (timm, fixed parameters) \u2192 cached 384-dimensional embeddings"],
    )
    draw_arrow(ax, main_cx, y3, main_cx, y4 + h4)

    # Stage 05: Model Heads (Classical Ceiling + Matched Access Controls/QSVC/VQC)
    y5, h5 = 0.160, 0.295
    draw_step_badge(ax, bx_x, y5 + 0.105, bx_w, 0.080, "05", "MODEL HEADS")

    # Left branch: High-capacity Classical Ceiling
    ceil_x = main_x
    ceil_w = 0.195
    ceil_cx = ceil_x + ceil_w / 2.0
    ceil_y = y5 + 0.018
    ceil_h = h5 - 0.068
    draw_box(
        ax, ceil_x, ceil_y, ceil_w, ceil_h,
        facecolor="#FFF1F2", edgecolor="#BE123C",
        header_tag="CLASSICAL CEILING", tag_color="#9F1239",
        title="PCA-128 RBF-SVM",
        lines=["All 2,638 train images", "Standardize + PCA-128", "C = 10, \u03b3 = 0.003"],
        title_size=9.4, body_size=7.6,
    )

    # Right outer container: Matched Access Protocol
    match_x = ceil_x + ceil_w + 0.020
    match_w = main_x + main_w - match_x
    match_cx = match_x + match_w / 2.0
    outer = FancyBboxPatch(
        (match_x, y5),
        match_w,
        h5,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        facecolor="#F8FAFC",
        edgecolor="#475569",
        linewidth=1.25,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(outer)
    ax.text(
        match_cx,
        y5 + h5 - 0.024,
        "MATCHED ACCESS REGIME: Per-seed refitted LDA-4  |  300 train images/class \u00d7 10 fixed seeds",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#1E293B",
        zorder=2,
    )

    # Three sub-boxes inside Matched Access
    sub_pad = 0.013
    sub_gap = 0.013
    sub_w = (match_w - 2 * sub_pad - 2 * sub_gap) / 3.0
    sub_y = y5 + 0.018
    sub_h = h5 - 0.068

    s1_x = match_x + sub_pad
    s2_x = s1_x + sub_w + sub_gap
    s3_x = s2_x + sub_w + sub_gap

    draw_box(
        ax, s1_x, sub_y, sub_w, sub_h,
        facecolor="#EFF6FF", edgecolor="#2563EB",
        header_tag="MATCHED CLASSICAL", tag_color="#1D4ED8",
        title="Classical Controls",
        lines=["Logistic Regression (C = 0.1)", "Linear SVM (C = 0.1)", "RBF-SVM (C = 1, \u03b3 = scale)"],
        title_size=9.2, body_size=7.5, zorder=2,
    )
    draw_box(
        ax, s2_x, sub_y, sub_w, sub_h,
        facecolor="#FFF7ED", edgecolor="#D97706",
        header_tag="QUANTUM KERNEL", tag_color="#B45309",
        title="QSVC (4 qubits)",
        lines=["Depth 1: H + RY/RZ + CZ", "Fidelity kernel + OvO Platt", "C = 3, default.qubit sim."],
        title_size=9.2, body_size=7.5, zorder=2,
    )
    draw_box(
        ax, s3_x, sub_y, sub_w, sub_h,
        facecolor="#FAF5FF", edgecolor="#7C3AED",
        header_tag="VARIATIONAL QUANTUM", tag_color="#6D28D9",
        title="VQC (4 qubits)",
        lines=["Depth 2: RY re-upload + Rot", "Cyclic CNOT \u2192 Linear + Softmax", "Adam lr=0.01, \u2264120 epochs"],
        title_size=9.2, body_size=7.5, zorder=2,
    )

    # Arrows from Stage 04 down to Ceiling and Matched Regime
    branch_y = 0.492
    ax.plot([main_cx, main_cx], [y4, branch_y], color="#475569", linewidth=1.4, zorder=4)
    ax.plot([ceil_cx, match_cx], [branch_y, branch_y], color="#475569", linewidth=1.4, zorder=4)
    draw_arrow(ax, ceil_cx, branch_y, ceil_cx, ceil_y + ceil_h)
    draw_arrow(ax, match_cx, branch_y, match_cx, y5 + h5)

    # Stage 06
    y6, h6 = 0.022, 0.088
    draw_step_badge(ax, bx_x, y6 + 0.008, bx_w, h6 - 0.016, "06", "EVALUATION")
    draw_box(
        ax, main_x, y6, main_w, h6,
        facecolor="#EFF6FF", edgecolor="#60A5FA",
        title="Validation-only selection  \u2192  single locked-test evaluation",
        lines=["Closed-set macro-F1 & 95% CI  |  Calibration (ECE, NLL, Brier)  |  Split ablation  |  LOCO open-set detection"],
    )

    # Arrows from Stage 05 boxes to Stage 06
    join_y = 0.134
    for cx_src, y_src in [
        (ceil_cx, ceil_y),
        (s1_x + sub_w / 2.0, sub_y),
        (s2_x + sub_w / 2.0, sub_y),
        (s3_x + sub_w / 2.0, sub_y),
    ]:
        ax.plot([cx_src, cx_src], [y_src, join_y], color="#475569", linewidth=1.3, zorder=4)
    ax.plot([ceil_cx, s3_x + sub_w / 2.0], [join_y, join_y], color="#475569", linewidth=1.3, zorder=4)
    draw_arrow(ax, main_cx, join_y, main_cx, y6 + h6)

    fig.tight_layout(pad=0.25)
    png_path = OUT_DIR / "figure2_workflow.png"
    svg_path = OUT_DIR / "figure2_workflow.svg"
    fig.savefig(png_path, dpi=350, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {png_path} ({png_path.stat().st_size} bytes) and {svg_path}")


if __name__ == "__main__":
    build_figure()
