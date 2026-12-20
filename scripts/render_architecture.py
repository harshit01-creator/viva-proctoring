"""Generate clean offline system architecture diagrams (docs/architecture.png and docs/architecture.pdf)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    facecolor: str,
    edgecolor: str,
) -> None:
    """Draw a rounded architecture component card with high zorder above connectors."""
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.10,rounding_size=0.16",
        linewidth=1.8,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=4,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h * 0.65,
        title,
        ha="center",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color="#0f172a",
        zorder=5,
    )
    ax.text(
        x + w / 2.0,
        y + h * 0.28,
        subtitle,
        ha="center",
        va="center",
        fontsize=7.9,
        color="#334155",
        zorder=5,
    )


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str = "",
    color: str = "#475569",
    rad: float = 0.0,
    lx: float | None = None,
    ly: float | None = None,
) -> None:
    """Draw directional connector underneath cards with crisp white-backed label."""
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.55,head_width=0.30",
            "color": color,
            "lw": 1.6,
            "connectionstyle": f"arc3,rad={rad}",
        },
        zorder=2,
    )
    if label:
        mx = lx if lx is not None else (x1 + x2) / 2.0
        my = ly if ly is not None else (y1 + y2) / 2.0
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=7.3,
            color="#0f172a",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#ffffff", "edgecolor": "#cbd5e1", "lw": 0.6, "alpha": 0.96},
            zorder=6,
        )


def render_architecture(docs_dir: Path = Path("docs")) -> tuple[Path, Path]:
    """Render docs/architecture.png and docs/architecture.pdf offline using Matplotlib."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(16.0, 9.6), dpi=200)
    ax.set_xlim(0.0, 16.0)
    ax.set_ylim(0.0, 9.6)
    ax.axis("off")
    fig.patch.set_facecolor("#f8fafc")

    ax.text(
        8.0,
        9.18,
        "Offline Viva Proctoring System — End-to-End Architecture (CPU-Only, <= 8 GB RAM)",
        ha="center",
        va="center",
        fontsize=14.0,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        8.0,
        8.82,
        "Team Mercu (KPRIET)  |  PS5 Proctoring & Grading + PS1 Adaptive Resource Router  |  /api/v1 & Live Portal",
        ha="center",
        va="center",
        fontsize=9.4,
        color="#475569",
    )

    # Row/column coordinates chosen with wide horizontal & vertical routing corridors
    # Column 1 (x=0.5..3.4): Client, Gateway, Session Manager
    _draw_box(ax, 0.5, 6.7, 2.9, 1.35, "Webcam / Mic Client", "Edge Kiosk & Demo UI\nVideo 300ms + Audio + Events", "#e0f2fe", "#0284c7")
    _draw_box(ax, 0.5, 4.1, 2.9, 1.4, "FastAPI Gateway", "Cookie & Token Guard\nLegacy + /api/v1 Contract", "#dbeafe", "#1d4ed8")
    _draw_box(ax, 0.5, 1.3, 2.9, 1.4, "Session Manager", "flow.py + assignments.py\nHashed Codes & Paper Order", "#e0e7ff", "#4338ca")

    # Column 2 (x=4.5..7.6): AI Pipeline Modules
    _draw_box(ax, 4.5, 7.0, 3.1, 1.25, "Identity (identity.py)", "InsightFace buffalo_s\n1-Face Check + Match + Lock", "#fef3c7", "#d97706")
    _draw_box(ax, 4.5, 5.15, 3.1, 1.3, "Monitor (monitor.py)", "YOLOv8s + MediaPipe + SCRFD\n5s Ring Buffer & 5m Recheck", "#fee2e2", "#dc2626")
    _draw_box(ax, 4.5, 3.2, 3.1, 1.3, "STT (stt.py)", "faster-whisper base/small int8\nPauses, Probs & WAV Capture", "#dcfce7", "#16a34a")
    _draw_box(ax, 4.5, 1.25, 3.1, 1.35, "Scoring (scorer.py)", "Keywords + MiniLM-L6-v2\n+ Comm & Confidence Heuristic", "#dcfce7", "#15803d")

    # Column 3 (x=8.7..11.7): Storage & Routing Hub
    _draw_box(ax, 8.7, 6.7, 3.0, 1.35, "Incident Store", "data/incidents/ (Gitignored)\nStill JPG + 5s WebP + WAV", "#ffedd5", "#ea580c")
    _draw_box(ax, 8.7, 4.1, 3.0, 1.4, "SQLite Database", "students, sessions, grants\nincidents, answers (WAL)", "#f1f5f9", "#475569")
    _draw_box(ax, 8.7, 1.25, 3.0, 1.45, "PS1 Adaptive Router", "router.py + router_v1.py\npsutil, LRU, Queue + Sim Cloud", "#f3e8ff", "#7e22ce")

    # Column 4 (x=12.7..15.5): Downstream LLM & Instructor Reporting
    _draw_box(ax, 12.7, 1.25, 2.8, 1.45, "Ollama (qwen2.5:3b)", "Local CPU LLM Judge\nBatched JSON (temp=0)", "#fae8ff", "#a21caf")
    _draw_box(ax, 12.7, 5.2, 2.8, 1.65, "Report & Dashboard", "report.py + /dashboard\nRecently Finished / Timeline", "#ccfbf1", "#0f766e")

    # Column 1 connectors
    _arrow(ax, 1.95, 6.7, 1.95, 5.5, "HTTPS / Form", lx=1.95, ly=6.12)
    _arrow(ax, 1.95, 4.1, 1.95, 2.7, "Lookup / Flow", lx=1.95, ly=3.42)

    # Gateway -> AI Modules (clean fan-out in corridor x=3.4..4.5)
    _arrow(ax, 3.4, 5.2, 4.5, 7.55, "Verify Face", rad=-0.08, lx=3.88, ly=6.62)
    _arrow(ax, 3.4, 5.0, 4.5, 5.75, "Frame", lx=3.92, ly=5.48)
    _arrow(ax, 3.4, 4.55, 4.5, 3.85, "Audio", lx=3.92, ly=4.22)
    _arrow(ax, 3.4, 2.0, 4.5, 1.9, "Q&A State", lx=3.95, ly=2.12)

    # STT -> Scorer
    _arrow(ax, 6.05, 3.2, 6.05, 2.6, "Transcript + Timing", lx=6.05, ly=2.9)

    # Identity / Monitor / STT / Scorer / Session -> Incident Store & SQLite (corridor x=7.6..8.7)
    _arrow(ax, 7.6, 7.55, 8.7, 7.45, "Ref / Mismatch", lx=8.15, ly=7.68)
    _arrow(ax, 7.6, 6.05, 8.7, 7.1, "JPG + 5s WebP", lx=8.15, ly=6.78)
    _arrow(ax, 7.6, 5.55, 8.7, 4.95, "Incidents", lx=8.15, ly=5.32)
    _arrow(ax, 7.6, 4.1, 8.7, 6.8, "Answer WAV", rad=-0.12, lx=8.12, ly=5.88)
    _arrow(ax, 7.6, 2.3, 8.7, 4.35, "Marks", rad=-0.08, lx=8.15, ly=3.45)

    # Session Manager -> SQLite along lower corridor y=0.6..4.1? Keep direct around y=0.55 to y=4.1 or through x=8.7
    _arrow(ax, 1.95, 1.3, 9.8, 4.1, "Sessions / Attempts", rad=0.34, lx=6.15, ly=0.55)

    # Scorer <-> PS1 Router <-> Ollama (clean bottom corridor)
    _arrow(ax, 7.6, 1.75, 8.7, 1.75, "route", lx=8.15, ly=1.96)
    _arrow(ax, 11.7, 1.98, 12.7, 1.98, "full_llm", lx=12.2, ly=2.22)
    _arrow(ax, 12.7, 1.5, 11.7, 1.5, "JSON", lx=12.2, ly=1.22)

    # Incident Store & SQLite -> Report & Dashboard
    _arrow(ax, 11.7, 7.2, 12.7, 6.3, "Media", lx=12.22, ly=6.92)
    _arrow(ax, 11.7, 4.85, 12.7, 5.75, "Queries", lx=12.22, ly=5.42)

    png_path = docs_dir / "architecture.png"
    pdf_path = docs_dir / "architecture.pdf"
    fig.tight_layout(pad=0.35)
    fig.savefig(png_path, dpi=200)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


if __name__ == "__main__":
    p_png, p_pdf = render_architecture()
    print(f"Generated {p_png} and {p_pdf}")
