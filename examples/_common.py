"""Shared helpers for the lesson scripts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # scripts run headless (CI); figures are saved, not shown
import matplotlib.pyplot as plt

ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 110,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
})


def save(fig, name):
    path = ASSETS / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path.relative_to(ASSETS.parent)}")


def header(title):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")
