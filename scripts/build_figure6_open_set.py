from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "artifacts" / "jacost_improved" / "tables" / "improved_open_set.csv"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_figure6() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]

    df = pd.read_csv(CSV_PATH)
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    bars = ax.bar(
        df["unknown"],
        df["test_auroc"],
        width=0.52,
        color="#72B7B2",
        edgecolor="#4B8F8A",
        linewidth=0.8,
        zorder=3,
    )
    ax.set_ylim(0.75, 1.00)
    ax.set_yticks([0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_ylabel("Locked-test AUROC", fontsize=10.5)
    ax.set_xlabel("Held-out unknown condition", fontsize=10.5)
    ax.set_title("Unknown-condition detection on the locked test (MSP)", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=9.8)

    for bar, val in zip(bars, df["test_auroc"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.004,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1E293B",
        )

    fig.tight_layout()
    png_path = OUT_DIR / "figure6_open_set_auroc.png"
    svg_path = OUT_DIR / "figure6_open_set_auroc.svg"
    fig.savefig(png_path, dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {png_path} ({png_path.stat().st_size} bytes) and {svg_path}")


if __name__ == "__main__":
    build_figure6()
