"""Regenerate publication-quality methodology figures (Phase 14.8).

Generates vector PDF (TrueType embedded fonts) and 600 DPI PNG previews for
the four methodology figures under ``publication_figures_v2/`` without altering
any checkpoints, datasets, experimental results, or existing figures. Includes
automatic renderer-based bounding-box checks for text containment and collisions.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.text import Text

# Embed TrueType fonts cleanly in vector PDF/PS outputs (Type 42)
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
        "axes.edgecolor": "#334155",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "mathtext.default": "regular",
    }
)

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "publication_figures_v2"

# Colorblind-safe Okabe-Ito-derived palette with distinct luminance contrast
PALETTE = {
    "blue_edge": "#005A8D",
    "blue_fill": "#EBF4FA",
    "amber_edge": "#B34B00",
    "amber_fill": "#FDF2E9",
    "teal_edge": "#006E52",
    "teal_fill": "#E8F6F1",
    "plum_edge": "#7E3F6D",
    "plum_fill": "#F7EEF4",
    "crimson_edge": "#A61B1B",
    "crimson_fill": "#FEF1F1",
    "slate_edge": "#334155",
    "slate_fill": "#F3F5F8",
    "sky_edge": "#1F78B4",
    "sky_fill": "#EDF7FC",
    "ink": "#111827",
    "muted": "#374151",
    "wire": "#1E293B",
    "white": "#FFFFFF",
}


class LayoutTracker:
    """Tracks boxes and their text artists to verify zero overflow or collisions."""

    def __init__(self, fig: plt.Figure, ax: plt.Axes) -> None:
        self.fig = fig
        self.ax = ax
        self.contained: list[tuple[FancyBboxPatch, list[Text], str]] = []
        self.all_texts: list[tuple[Text, str]] = []

    def track_box(self, patch: FancyBboxPatch, texts: list[Text], label: str) -> None:
        self.contained.append((patch, texts, label))
        for txt in texts:
            self.all_texts.append((txt, label))

    def track_text(self, txt: Text, label: str) -> None:
        self.all_texts.append((txt, label))

    def verify(self, fig_name: str) -> list[str]:
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        warnings: list[str] = []

        # 1. Check text stays inside its own enclosing box
        for patch, texts, label in self.contained:
            pb = patch.get_window_extent(renderer)
            for txt in texts:
                tb = txt.get_window_extent(renderer)
                if tb.x0 < pb.x0 + 1.0 or tb.x1 > pb.x1 - 1.0 or tb.y0 < pb.y0 + 1.0 or tb.y1 > pb.y1 - 1.0:
                    warnings.append(
                        f"[{fig_name}] OVERFLOW in '{label}': text='{txt.get_text()[:32]!r}' "
                        f"tb=({tb.x0:.1f},{tb.y0:.1f},{tb.x1:.1f},{tb.y1:.1f}) vs "
                        f"pb=({pb.x0:.1f},{pb.y0:.1f},{pb.x1:.1f},{pb.y1:.1f})"
                    )

        # 2. Check pairwise non-overlap across distinct text elements
        boxes = [(txt.get_window_extent(renderer), lbl, txt.get_text()[:24]) for txt, lbl in self.all_texts]
        for i in range(len(boxes)):
            b1, l1, s1 = boxes[i]
            for j in range(i + 1, len(boxes)):
                b2, l2, s2 = boxes[j]
                if (b1.x0 < b2.x1 - 1.5) and (b2.x0 < b1.x1 - 1.5) and (b1.y0 < b2.y1 - 1.5) and (b2.y0 < b1.y1 - 1.5):
                    warnings.append(
                        f"[{fig_name}] COLLISION between '{l1}' ({s1!r}) and '{l2}' ({s2!r})"
                    )
        return warnings


def _new_canvas(
    width_in: float,
    height_in: float,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> tuple[plt.Figure, plt.Axes, LayoutTracker]:
    fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=300)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    return fig, ax, LayoutTracker(fig, ax)


def _draw_box(
    ax: plt.Axes,
    tracker: LayoutTracker,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str = "",
    body: str = "",
    edge: str = PALETTE["slate_edge"],
    fill: str = PALETTE["white"],
    lw: float = 1.15,
    ls: str = "-",
    pad: float = 0.04,
    title_size: float = 9.4,
    body_size: float = 9.0,
    title_color: str = PALETTE["ink"],
    body_color: str = PALETTE["muted"],
    zorder: int = 3,
    ha: str = "center",
    title_y_frac: float = 0.78,
    body_y_frac: float = 0.36,
    label: str = "box",
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.14",
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)

    texts: list[Text] = []
    tx = x + w / 2.0 if ha == "center" else x + 0.25
    if title and body:
        t1 = ax.text(
            tx,
            y + h * title_y_frac,
            title,
            ha=ha,
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            linespacing=1.16,
            zorder=zorder + 1,
        )
        t2 = ax.text(
            tx,
            y + h * body_y_frac,
            body,
            ha=ha,
            va="center",
            fontsize=body_size,
            color=body_color,
            linespacing=1.22,
            zorder=zorder + 1,
        )
        texts.extend([t1, t2])
    elif title:
        t1 = ax.text(
            tx,
            y + h * 0.5,
            title,
            ha=ha,
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            linespacing=1.18,
            zorder=zorder + 1,
        )
        texts.append(t1)
    elif body:
        t2 = ax.text(
            tx,
            y + h * 0.5,
            body,
            ha=ha,
            va="center",
            fontsize=body_size,
            color=body_color,
            linespacing=1.22,
            zorder=zorder + 1,
        )
        texts.append(t2)

    tracker.track_box(patch, texts, label or title or "box")
    return patch


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = PALETTE["ink"],
    lw: float = 1.25,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 4,
    mutation_scale: float = 10.5,
) -> None:
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)


def _draw_gate_box(
    ax: plt.Axes,
    tracker: LayoutTracker,
    cx: float,
    cy: float,
    w: float,
    h: float,
    label_txt: str,
    edge: str,
    fill: str,
    fontsize: float = 9.0,
    lw: float = 1.05,
    track_label: str = "gate",
) -> None:
    box = FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
        zorder=4,
    )
    ax.add_patch(box)
    txt = ax.text(
        cx,
        cy,
        label_txt,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=PALETTE["ink"],
        linespacing=1.14,
        zorder=5,
    )
    tracker.track_box(box, [txt], track_label)


def _draw_cnot(
    ax: plt.Axes,
    x: float,
    y_ctrl: float,
    y_targ: float,
    color: str = PALETTE["ink"],
    radius: float = 0.16,
    lw: float = 1.2,
) -> None:
    ax.plot([x, x], [y_ctrl, y_targ], color=color, lw=lw, zorder=3)
    ctrl = Circle((x, y_ctrl), radius=0.075, facecolor=color, edgecolor=color, zorder=5)
    ax.add_patch(ctrl)
    targ = Circle((x, y_targ), radius=radius, facecolor=PALETTE["white"], edgecolor=color, lw=lw, zorder=5)
    ax.add_patch(targ)
    ax.plot([x - radius, x + radius], [y_targ, y_targ], color=color, lw=lw, zorder=6)
    ax.plot([x, x], [y_targ - radius, y_targ + radius], color=color, lw=lw, zorder=6)


def _save_figure(fig: plt.Figure, tracker: LayoutTracker, stem: str) -> tuple[Path, Path]:
    warnings = tracker.verify(stem)
    if warnings:
        for w in warnings:
            print("LAYOUT WARNING:", w)
    else:
        print(f"Layout verification passed cleanly: {stem}")
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, format="png", dpi=600, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return pdf_path, png_path


# ==============================================================================
# FIGURE 1: OVERALL SYSTEM ARCHITECTURE & THREE SEPARATED DATA PATHWAYS
# ==============================================================================
def build_fig01() -> tuple[Path, Path]:
    # Rendered at 7.20 in (~183 mm; >= 9.0 pt at 175 mm width using >= 9.4 pt fonts)
    fig, ax, tracker = _new_canvas(7.20, 8.05, (0.0, 20.0), (0.0, 22.0))

    # ---- STEP 1: BENCHMARK DATASETS & PARTITIONS ----
    step1_bg = _draw_box(
        ax, tracker, 0.25, 17.30, 19.50, 4.45, edge=PALETTE["slate_edge"], fill=PALETTE["slate_fill"], lw=1.2, zorder=1, label="Step1_outer"
    )
    t = ax.text(
        0.55,
        21.35,
        "1. Benchmark Datasets & Stratified Splits  (10 Seeds: 60% Train / 20% Val / 20% Test)",
        ha="left",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color=PALETTE["ink"],
        zorder=3,
    )
    tracker.track_box(step1_bg, [t], "Step1_header")

    _draw_box(
        ax,
        tracker,
        0.50,
        17.55,
        6.10,
        3.35,
        title="Banknote Authentication",
        body="N = 1,348 (24 dup. removed)\n4 raw features -> 4 qubits\n(no PCA applied)\nUntouched real corpus",
        edge=PALETTE["teal_edge"],
        fill=PALETTE["teal_fill"],
        title_size=9.4,
        body_size=9.2,
        title_y_frac=0.83,
        body_y_frac=0.38,
        label="Dataset_Banknote",
    )
    _draw_box(
        ax,
        tracker,
        6.95,
        17.55,
        6.10,
        3.35,
        title="Synthetic Benchmarks",
        body="Two Moons (N = 200, 2q)\nConc. Circles (N = 200, 2q)\nIndependent per-seed\n2D synthetic realizations",
        edge=PALETTE["blue_edge"],
        fill=PALETTE["blue_fill"],
        title_size=9.4,
        body_size=9.2,
        title_y_frac=0.83,
        body_y_frac=0.38,
        label="Dataset_Synthetic",
    )
    _draw_box(
        ax,
        tracker,
        13.40,
        17.55,
        6.10,
        3.35,
        title="Breast Cancer Wisconsin",
        body="N = 569; 30 feat. -> 4q (PCA)\nExploratory benchmark only\n(Phase 4 seed-42 test\noverlap disclosed)",
        edge=PALETTE["crimson_edge"],
        fill=PALETTE["crimson_fill"],
        title_size=9.4,
        body_size=9.2,
        title_y_frac=0.83,
        body_y_frac=0.38,
        label="Dataset_BreastCancer",
    )

    # ---- PATHWAY A: TRAINING (60% TRAIN) ----
    pa_bg = _draw_box(
        ax, tracker, 0.25, 10.25, 19.50, 6.20, edge=PALETTE["blue_edge"], fill="#F6FAFD", lw=1.1, ls="-", zorder=1, label="PathwayA"
    )
    ta = ax.text(
        1.65,
        16.12,
        "PATHWAY A — TRAINING  (60% Train Split; No Validation/Test Access)",
        ha="left",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color=PALETTE["blue_edge"],
        zorder=2,
    )
    tracker.track_box(pa_bg, [ta], "PathwayA_header")

    _draw_box(
        ax,
        tracker,
        0.50,
        12.70,
        5.90,
        3.00,
        title="2. Train-Only Preprocessing",
        body="Fit StandardScaler & PCA\n(when d > 4) on X_train.\nFreeze fitted transform.",
        edge=PALETTE["blue_edge"],
        fill=PALETTE["white"],
        title_size=9.4,
        body_size=9.2,
        title_y_frac=0.81,
        body_y_frac=0.36,
        label="Step2_Preproc",
    )
    _draw_box(
        ax,
        tracker,
        6.85,
        12.70,
        6.35,
        3.00,
        title="3. Clean QNN Training",
        body="12 architectures / seed:\nL in {1,2,4,6}; none / lin / circ.\nAdam BCE (alpha=1, clean)",
        edge=PALETTE["blue_edge"],
        fill=PALETTE["blue_fill"],
        title_size=9.4,
        body_size=9.2,
        title_y_frac=0.81,
        body_y_frac=0.36,
        label="Step3_QNNTrain",
    )
    _draw_box(
        ax,
        tracker,
        13.65,
        12.70,
        5.85,
        3.00,
        title="5. Frozen Checkpoints",
        body="480 static QNN models\n(4 datasets x 10 seeds x 12).\nWeights locked pre-select.",
        edge=PALETTE["slate_edge"],
        fill=PALETTE["slate_fill"],
        lw=1.35,
        title_size=9.4,
        body_size=9.2,
        title_y_frac=0.81,
        body_y_frac=0.36,
        label="Step5_FrozenPool",
    )

    _draw_box(
        ax,
        tracker,
        0.50,
        10.42,
        12.70,
        2.00,
        title="4. Fold-Local Classical Baselines  (6 Models)",
        body="Dummy, LogReg, SVM-RBF, Tuned RFF, Random Forest, MLP.\nTrain-only 5-fold inner CV (20 Optuna trials for SVM & RFF);\nreproducible fitted pipelines frozen before test.",
        edge=PALETTE["plum_edge"],
        fill=PALETTE["plum_fill"],
        title_size=9.4,
        body_size=9.0,
        title_y_frac=0.81,
        body_y_frac=0.34,
        label="Step4_Classical",
    )

    _draw_arrow(ax, (1.00, 17.25), (1.00, 15.75), color=PALETTE["blue_edge"], lw=1.4)
    tb = ax.text(
        1.25,
        16.82,
        "X_train (60%)",
        ha="left",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=PALETTE["blue_edge"],
    )
    tracker.track_text(tb, "Arrow_Xtrain")
    _draw_arrow(ax, (6.44, 14.20), (6.81, 14.20), color=PALETTE["blue_edge"], lw=1.4)
    _draw_arrow(ax, (3.45, 12.66), (3.45, 12.46), color=PALETTE["plum_edge"], lw=1.3)
    _draw_arrow(ax, (13.24, 14.20), (13.61, 14.20), color=PALETTE["blue_edge"], lw=1.4)

    # ---- PATHWAY B: VALIDATION & SELECTION (20% VAL) ----
    pb_bg = _draw_box(
        ax, tracker, 0.25, 4.70, 19.50, 4.75, edge=PALETTE["amber_edge"], fill="#FEF9F4", lw=1.1, ls="--", zorder=1, label="PathwayB"
    )
    tb_hdr = ax.text(
        1.65,
        9.12,
        "PATHWAY B — VALIDATION & SELECTION  (20% Val Split)",
        ha="left",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color=PALETTE["amber_edge"],
        zorder=2,
    )
    tracker.track_box(pb_bg, [tb_hdr], "PathwayB_header")

    _draw_box(
        ax,
        tracker,
        0.50,
        4.95,
        6.00,
        3.75,
        title="6. Noisy Validation",
        body="Apply frozen transform.\nKraus depol. + T1/T2 noise:\np_eff in {0.001, 0.005,\n0.015, 0.030}.\nASAP DAG resource profile.",
        edge=PALETTE["amber_edge"],
        fill=PALETTE["white"],
        title_size=9.4,
        body_size=9.2,
        title_y_frac=0.86,
        body_y_frac=0.40,
        label="Step6_NoisyVal",
    )
    _draw_box(
        ax,
        tracker,
        6.90,
        4.95,
        6.60,
        3.75,
        title="7. Scalarized Selection",
        body="Checks: n_q<=4, D<=35,\nCNOT<=24, G_tot<=100, P<=80.\nMinimize J = L_val(p)\n+ 0.15 G_norm + 0.10 D_norm\n+ 0.20 R  vs. comparators.",
        edge=PALETTE["teal_edge"],
        fill=PALETTE["teal_fill"],
        title_size=9.4,
        body_size=9.2,
        title_y_frac=0.86,
        body_y_frac=0.40,
        label="Step7_Selection",
    )
    _draw_box(
        ax,
        tracker,
        13.90,
        4.95,
        5.60,
        3.75,
        title="8. Freeze Gate",
        body="Lock chosen QNN a*,\nweights theta*, classical\nmodels & scalers/PCA\nprior to test access.",
        edge=PALETTE["crimson_edge"],
        fill=PALETTE["amber_fill"],
        lw=1.55,
        ls="--",
        title_size=9.4,
        body_size=9.2,
        title_y_frac=0.85,
        body_y_frac=0.40,
        label="Step8_Freeze",
    )

    # Clean orthogonal routing channels between Step 1/A -> B without crossing text
    _draw_arrow(ax, (0.38, 17.25), (0.38, 9.52), color=PALETTE["amber_edge"], lw=1.3, ls="--")
    tv = ax.text(
        0.58,
        9.82,
        "X_val (20%) to validation",
        ha="left",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=PALETTE["amber_edge"],
        bbox=dict(boxstyle="round,pad=0.10", fc=PALETTE["white"], ec="none"),
        zorder=5,
    )
    tracker.track_text(tv, "Arrow_Xval")

    # Orthogonal channel: Step 5 bottom -> down to y=9.82 -> left to x=1.00 -> down into Step 6
    ax.plot([15.20, 15.20, 1.00], [12.66, 9.82, 9.82], color=PALETTE["slate_edge"], lw=1.25, zorder=4)
    _draw_arrow(ax, (1.00, 9.82), (1.00, 8.75), color=PALETTE["slate_edge"], lw=1.25)
    tw = ax.text(
        11.80,
        9.82,
        "Read-only frozen QNN weights",
        ha="center",
        va="center",
        fontsize=9.2,
        color=PALETTE["slate_edge"],
        bbox=dict(boxstyle="round,pad=0.12", fc=PALETTE["white"], ec="none"),
        zorder=5,
    )
    tracker.track_text(tw, "Arrow_FrozenWeights")

    # Orthogonal channel: Step 4 right -> right into empty quadrant -> straight down into Step 8
    ax.plot([13.25, 17.20], [11.35, 11.35], color=PALETTE["plum_edge"], lw=1.2, ls="--", zorder=4)
    _draw_arrow(ax, (17.20, 11.35), (17.20, 8.75), color=PALETTE["plum_edge"], lw=1.2, ls="--")
    _draw_arrow(ax, (6.54, 6.82), (6.86, 6.82), color=PALETTE["teal_edge"], lw=1.4)
    _draw_arrow(ax, (13.54, 6.82), (13.86, 6.82), color=PALETTE["crimson_edge"], lw=1.4)

    # ---- PATHWAY C: HELD-OUT TEST (20% TEST) ----
    pc_bg = _draw_box(
        ax, tracker, 0.25, 0.25, 19.50, 3.70, edge=PALETTE["crimson_edge"], fill="#FEF6F6", lw=1.15, ls="-.", zorder=1, label="PathwayC"
    )
    tc_hdr = ax.text(
        0.55,
        3.62,
        "PATHWAY C — HELD-OUT TEST  (20% Test Split)",
        ha="left",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color=PALETTE["crimson_edge"],
        zorder=2,
    )
    tracker.track_box(pc_bg, [tc_hdr], "PathwayC_header")

    _draw_box(
        ax,
        tracker,
        0.50,
        0.50,
        5.90,
        2.70,
        title="Held-Out Isolation",
        body="X_test, y_test held locked.\nZero gradient, scaler, or\nselection feedback allowed.",
        edge=PALETTE["crimson_edge"],
        fill=PALETTE["white"],
        ls="-.",
        title_size=9.4,
        body_size=9.2,
        title_y_frac=0.80,
        body_y_frac=0.35,
        label="StepC_Isolation",
    )
    _draw_box(
        ax,
        tracker,
        6.85,
        0.50,
        6.35,
        2.70,
        title="9. One-Time Test Evaluation",
        body="Evaluate frozen QNNs, selection\npolicies & classical models\nonce on clean & noisy X_test.",
        edge=PALETTE["crimson_edge"],
        fill=PALETTE["crimson_fill"],
        lw=1.35,
        title_size=9.4,
        body_size=9.2,
        title_y_frac=0.80,
        body_y_frac=0.35,
        label="Step9_TestEval",
    )
    _draw_box(
        ax,
        tracker,
        13.65,
        0.50,
        5.85,
        2.70,
        title="10. Statistical Audit",
        body="10-seed Acc, AUC, BCE,\nbootstrap CIs & regime split\n(exploratory Breast Cancer).",
        edge=PALETTE["slate_edge"],
        fill=PALETTE["slate_fill"],
        lw=1.3,
        title_size=9.4,
        body_size=9.2,
        title_y_frac=0.80,
        body_y_frac=0.35,
        label="Step10_Stats",
    )

    _draw_arrow(ax, (19.64, 17.25), (19.64, 4.02), color=PALETTE["crimson_edge"], lw=1.3, ls="-.")
    tt = ax.text(
        19.35,
        4.30,
        "X_test (20%) locked until Step 8",
        ha="right",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=PALETTE["crimson_edge"],
        bbox=dict(boxstyle="round,pad=0.10", fc=PALETTE["white"], ec="none"),
        zorder=5,
    )
    tracker.track_text(tt, "Arrow_Xtest")
    _draw_arrow(ax, (6.44, 1.85), (6.81, 1.85), color=PALETTE["crimson_edge"], lw=1.4)
    # Orthogonal step 8 freeze -> step 9 test evaluation (stays completely clear of header and badge)
    ax.plot([14.40, 14.40, 12.40], [4.90, 4.32, 4.32], color=PALETTE["crimson_edge"], lw=1.4, zorder=4)
    _draw_arrow(ax, (12.40, 4.32), (12.40, 3.25), color=PALETTE["crimson_edge"], lw=1.4)
    _draw_arrow(ax, (13.24, 1.85), (13.61, 1.85), color=PALETTE["slate_edge"], lw=1.4)

    return _save_figure(fig, tracker, "fig01_overall_system_architecture")


# ==============================================================================
# FIGURE 2: QUANTUM DATA RE-UPLOADING CIRCUIT & CLASSICAL READOUT
# ==============================================================================
def build_fig02() -> tuple[Path, Path]:
    fig, ax, tracker = _new_canvas(7.20, 5.45, (0.0, 24.4), (0.0, 16.8))

    wire_ys = [14.1, 12.1, 10.1, 8.1]

    t_top = ax.text(
        12.2,
        16.25,
        "4-Qubit Repeated Data Re-Uploading Classifier  (α = 1 across clean-trained checkpoints)",
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    tracker.track_text(t_top, "fig02_top")

    for q_idx, wy in enumerate(wire_ys):
        tq = ax.text(
            0.70,
            wy,
            f"$q_{q_idx}\\,|0\\rangle$",
            ha="center",
            va="center",
            fontsize=9.4,
            fontweight="bold",
            color=PALETTE["ink"],
            zorder=4,
        )
        tracker.track_text(tq, f"ket_{q_idx}")
        ax.plot([1.35, 18.25], [wy, wy], color=PALETTE["wire"], lw=1.15, zorder=1)

    # ---- BLOCK 1 (EXPANDED FULL GATE BOXES, WIDE MARGINS) ----
    b1_x = 1.50
    b1_w = 10.95
    b1_bg = FancyBboxPatch(
        (b1_x, 7.05),
        b1_w,
        8.05,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor="#F8FBFD",
        edgecolor=PALETTE["blue_edge"],
        linewidth=1.05,
        linestyle="--",
        zorder=0,
    )
    ax.add_patch(b1_bg)
    tb1 = ax.text(
        b1_x + b1_w / 2.0,
        15.42,
        "Layer ℓ = 1  (Re-Uploading + Entanglement)",
        ha="center",
        va="center",
        fontsize=9.3,
        fontweight="bold",
        color=PALETTE["blue_edge"],
        zorder=4,
    )
    tracker.track_text(tb1, "block1_title")

    for q_idx, wy in enumerate(wire_ys):
        _draw_gate_box(
            ax, tracker, b1_x + 1.65, wy, 2.90, 1.38,
            f"$R_X$\n$(\\alpha x_{q_idx}+\\theta_{{1,{q_idx},0}})$",
            edge=PALETTE["sky_edge"], fill=PALETTE["sky_fill"], fontsize=9.0, track_label=f"RX1_{q_idx}",
        )
        _draw_gate_box(
            ax, tracker, b1_x + 4.85, wy, 2.90, 1.38,
            f"$R_Y$\n$(\\alpha x_{q_idx}+\\theta_{{1,{q_idx},1}})$",
            edge=PALETTE["sky_edge"], fill=PALETTE["sky_fill"], fontsize=9.0, track_label=f"RY1_{q_idx}",
        )
        _draw_gate_box(
            ax, tracker, b1_x + 7.45, wy, 1.85, 1.38,
            f"$R_Z$\n$(\\theta_{{1,{q_idx},2}})$",
            edge=PALETTE["teal_edge"], fill=PALETTE["teal_fill"], fontsize=9.0, track_label=f"RZ1_{q_idx}",
        )

    ent1 = FancyBboxPatch(
        (b1_x + 8.70, 7.28), 2.05, 7.60,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor=PALETTE["amber_fill"], edgecolor=PALETTE["amber_edge"], linewidth=0.95, linestyle=":", zorder=2,
    )
    ax.add_patch(ent1)
    _draw_cnot(ax, b1_x + 9.08, wire_ys[0], wire_ys[1], color=PALETTE["ink"])
    _draw_cnot(ax, b1_x + 9.72, wire_ys[1], wire_ys[2], color=PALETTE["ink"])
    _draw_cnot(ax, b1_x + 10.36, wire_ys[2], wire_ys[3], color=PALETTE["ink"])

    # ---- ELLIPSIS BREAK (L - 2 REPEATED LAYERS) ----
    for wy in wire_ys:
        _draw_gate_box(ax, tracker, 12.95, wy, 0.60, 0.70, "...", edge=PALETTE["white"], fill=PALETTE["white"], fontsize=11.0, track_label=f"dots_{wy}")
    tdots = ax.text(12.95, 15.42, "...", ha="center", va="center", fontsize=11.0, fontweight="bold", color=PALETTE["muted"])
    tracker.track_text(tdots, "dots_hdr")

    # ---- BLOCK L (COMPACT LAYER L RE-UPLOADING + ENTANGLER) ----
    bL_x = 13.45
    bL_w = 4.35
    bL_bg = FancyBboxPatch(
        (bL_x, 7.05), bL_w, 8.05,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor="#F8FBFD", edgecolor=PALETTE["blue_edge"], linewidth=1.05, linestyle="--", zorder=0,
    )
    ax.add_patch(bL_bg)
    tbL = ax.text(
        bL_x + bL_w / 2.0,
        15.42,
        "Layer ℓ = L",
        ha="center",
        va="center",
        fontsize=9.3,
        fontweight="bold",
        color=PALETTE["blue_edge"],
        zorder=4,
    )
    tracker.track_text(tbL, "blockL_title")

    for q_idx, wy in enumerate(wire_ys):
        _draw_gate_box(
            ax, tracker, bL_x + 1.18, wy, 2.00, 1.38,
            f"$R_Z R_Y R_X$\n$(x_{q_idx}, \\theta_{{L,{q_idx}}})$",
            edge=PALETTE["sky_edge"], fill=PALETTE["sky_fill"], fontsize=9.0, track_label=f"UL_{q_idx}",
        )

    entL = FancyBboxPatch(
        (bL_x + 2.40, 7.28), 1.80, 7.60,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor=PALETTE["amber_fill"], edgecolor=PALETTE["amber_edge"], linewidth=0.95, linestyle=":", zorder=2,
    )
    ax.add_patch(entL)
    _draw_cnot(ax, bL_x + 2.75, wire_ys[0], wire_ys[1], color=PALETTE["ink"])
    _draw_cnot(ax, bL_x + 3.30, wire_ys[1], wire_ys[2], color=PALETTE["ink"])
    _draw_cnot(ax, bL_x + 3.85, wire_ys[2], wire_ys[3], color=PALETTE["ink"])

    # Clean callout pointing to Topology-Dependent Entangler
    tc_ent = ax.text(
        14.60,
        5.90,
        "Topology-Dependent Entangling Block\n(Linear Shown; Alternates with None or Circular)",
        ha="center",
        va="center",
        fontsize=9.1,
        color=PALETTE["amber_edge"],
        fontweight="bold",
        linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.18", fc=PALETTE["amber_fill"], ec=PALETTE["amber_edge"], lw=0.95),
        zorder=5,
    )
    tracker.track_text(tc_ent, "ent_callout")
    _draw_arrow(ax, (16.75, 6.45), (16.75, 7.20), color=PALETTE["amber_edge"], lw=1.15, mutation_scale=9.5)

    # ---- PAULI-Z MEASUREMENTS & CLASSICAL READOUT ----
    meas_x = 18.65
    for q_idx, wy in enumerate(wire_ys):
        _draw_gate_box(
            ax, tracker, meas_x, wy, 1.15, 1.05,
            f"$\\langle Z_{q_idx}\\rangle$",
            edge=PALETTE["crimson_edge"], fill=PALETTE["crimson_fill"], fontsize=9.4, track_label=f"meas_{q_idx}",
        )
        _draw_arrow(ax, (meas_x + 0.62, wy), (20.25, 11.10), color=PALETTE["plum_edge"], lw=1.15, mutation_scale=9.5)

    tw0 = ax.text(
        19.72, 13.70, "$\\tilde{w}_0$",
        ha="center", va="center", fontsize=9.2, color=PALETTE["plum_edge"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.06", fc=PALETTE["white"], ec="none"), zorder=5,
    )
    tw3 = ax.text(
        19.72, 8.45, "$\\tilde{w}_3$",
        ha="center", va="center", fontsize=9.2, color=PALETTE["plum_edge"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.06", fc=PALETTE["white"], ec="none"), zorder=5,
    )
    tracker.track_text(tw0, "w0")
    tracker.track_text(tw3, "w3")

    _draw_box(
        ax,
        tracker,
        20.30,
        8.60,
        3.85,
        5.00,
        title="Classical\nReadout",
        body="Logit $\\eta(x)$:\n$3(\\Sigma\\tilde{w}_i\\langle Z_i\\rangle+b)$\n\nOutput:\n$\\hat{p} = \\sigma(\\eta(x))$",
        edge=PALETTE["plum_edge"],
        fill=PALETTE["plum_fill"],
        lw=1.3,
        title_size=9.3,
        body_size=9.0,
        title_y_frac=0.83,
        body_y_frac=0.33,
        label="Readout_Box",
    )

    # ---- BOTTOM MATHEMATICAL DEFINITIONS (STRICTLY CONTAINED) ----
    eq_bg = _draw_box(
        ax, tracker, 0.30, 0.30, 23.80, 4.95, edge=PALETTE["slate_edge"], fill=PALETTE["slate_fill"], lw=1.15, zorder=2, label="Eq_Strip"
    )
    t_eq_hdr = ax.text(0.65, 4.82, "Circuit Parameterization & Classical Readout Definitions", ha="left", va="center", fontsize=9.4, fontweight="bold", color=PALETTE["ink"], zorder=3)
    t_eq1 = ax.text(0.65, 3.72, "1) Re-uploading: $x_i \\leftarrow x_{i\\,\\mathrm{mod}\\,d_x}$, $\\alpha = 1$ (clean-trained); trainable $\\theta \\in \\mathbb{R}^{L\\times n_q\\times 3}$.", ha="left", va="center", fontsize=9.1, color=PALETTE["ink"], zorder=3)
    t_eq2 = ax.text(0.65, 2.35, "2) Readout weights: $\\tilde{w}_i = |w_i| / (\\sum_{j=0}^{n_q-1}|w_j| + \\varepsilon)$ with $\\varepsilon = 10^{-8}$, $w \\in \\mathbb{R}^{n_q}$, $b \\in \\mathbb{R}$.", ha="left", va="center", fontsize=9.1, color=PALETTE["ink"], zorder=3)
    t_eq3 = ax.text(0.65, 0.98, "3) Binary logit & probability: $\\eta(x) = 3(\\sum_{i=0}^{n_q-1}\\tilde{w}_i\\langle Z_i\\rangle + b)$, $\\hat{p}(y=1\\mid x) = \\sigma(\\eta(x))$ (clip $[-15,15]$).", ha="left", va="center", fontsize=9.1, color=PALETTE["ink"], zorder=3)
    tracker.track_box(eq_bg, [t_eq_hdr, t_eq1, t_eq2, t_eq3], "Eq_Strip")

    return _save_figure(fig, tracker, "fig02_quantum_data_reuploading_circuit")


# ==============================================================================
# FIGURE 3: ENTANGLEMENT TOPOLOGY COMPARISON & ASAP LOGICAL DEPTH ACCOUNTING
# ==============================================================================
def build_fig03() -> tuple[Path, Path]:
    fig, ax, tracker = _new_canvas(7.20, 6.25, (0.0, 20.8), (0.0, 17.8))

    panels = [
        {
            "key": "none",
            "y0": 12.10,
            "h": 5.40,
            "edge": PALETTE["teal_edge"],
            "fill": "#F4FAF8",
            "title": "(a) Non-Entangling Topology  (No CNOT Gates)",
            "table_title": "Resource Accounting (n_q = 4)",
            "table_body": (
                "Per layer (L = 1):\n"
                "  • 12 1Q rotations (RX, RY, RZ)\n"
                "  • 0 CNOTs  (12 total/layer)\n"
                "Full L-layer circuit:\n"
                "  • ASAP logical depth: D = 3L\n"
                "  • L=1,2,4,6 -> D=3, 6, 12, 18 (<= 35)"
            ),
        },
        {
            "key": "linear",
            "y0": 6.20,
            "h": 5.40,
            "edge": PALETTE["blue_edge"],
            "fill": "#F3F8FC",
            "title": "(b) Linear Nearest-Neighbor Topology  (Open Chain)",
            "table_title": "Resource Accounting (n_q = 4)",
            "table_body": (
                "Per layer (L = 1):\n"
                "  • 12 1Q rotations + 3 CNOTs\n"
                "  • Chain q0->q1, q1->q2, q2->q3 (15/lyr)\n"
                "Full L-layer circuit:\n"
                "  • ASAP logical depth: D = 1 + 5L\n"
                "  • L=1,2,4,6 -> D=6, 11, 21, 31 (<= 35)"
            ),
        },
        {
            "key": "circular",
            "y0": 0.30,
            "h": 5.40,
            "edge": PALETTE["plum_edge"],
            "fill": "#FAF4F8",
            "title": "(c) Circular Ring Topology  (Closed Boundary)",
            "table_title": "Resource Accounting (n_q = 4)",
            "table_body": (
                "Per layer (L = 1):\n"
                "  • 12 1Q rotations + 4 CNOTs\n"
                "  • + wrap CNOT q3->q0  (16/layer)\n"
                "Full L-layer circuit:\n"
                "  • ASAP logical depth: D = 7L\n"
                "  • D=7, 14, 28 (L=6 gives D=42>35: excl.)"
            ),
        },
    ]

    for panel in panels:
        y0 = panel["y0"]
        h = panel["h"]
        p_bg = _draw_box(ax, tracker, 0.25, y0, 20.30, h, edge=panel["edge"], fill=panel["fill"], lw=1.2, zorder=1, label=f"Panel_{panel['key']}")
        tp = ax.text(0.55, y0 + h - 0.36, panel["title"], ha="left", va="center", fontsize=9.8, fontweight="bold", color=panel["edge"], zorder=3)
        tracker.track_box(p_bg, [tp], f"PanelHdr_{panel['key']}")

        wy_list = [y0 + 4.18, y0 + 3.16, y0 + 2.14, y0 + 1.12]
        for q_idx, wy in enumerate(wy_list):
            tq = ax.text(0.78, wy, f"$q_{q_idx}$", ha="center", va="center", fontsize=9.5, fontweight="bold", color=PALETTE["ink"], zorder=4)
            tracker.track_text(tq, f"{panel['key']}_q{q_idx}")
            ax.plot([1.15, 10.65], [wy, wy], color=PALETTE["wire"], lw=1.15, zorder=1)

            _draw_gate_box(ax, tracker, 1.95, wy, 1.00, 0.66, "$R_X$", edge=PALETTE["sky_edge"], fill=PALETTE["white"], fontsize=9.2, track_label=f"{panel['key']}_rx{q_idx}")
            _draw_gate_box(ax, tracker, 3.22, wy, 1.00, 0.66, "$R_Y$", edge=PALETTE["sky_edge"], fill=PALETTE["white"], fontsize=9.2, track_label=f"{panel['key']}_ry{q_idx}")
            _draw_gate_box(ax, tracker, 4.49, wy, 1.00, 0.66, "$R_Z$", edge=PALETTE["teal_edge"], fill=PALETTE["white"], fontsize=9.2, track_label=f"{panel['key']}_rz{q_idx}")

        ax.plot([5.35, 5.35], [y0 + 0.72, y0 + 4.55], color="#94A3B8", lw=0.95, ls=":", zorder=2)

        key = panel["key"]
        if key == "none":
            _draw_box(
                ax,
                tracker,
                5.72,
                y0 + 1.45,
                4.60,
                2.40,
                title="No CNOT Gates",
                body="Identity stage\n(qubits uncoupled)",
                edge=PALETTE["teal_edge"],
                fill=PALETTE["white"],
                ls="--",
                title_size=9.4,
                body_size=9.2,
                title_y_frac=0.70,
                body_y_frac=0.30,
                zorder=5,
                label="NoCNOT_box",
            )
        elif key == "linear":
            _draw_cnot(ax, 6.25, wy_list[0], wy_list[1], color=PALETTE["ink"])
            _draw_cnot(ax, 7.65, wy_list[1], wy_list[2], color=PALETTE["ink"])
            _draw_cnot(ax, 9.05, wy_list[2], wy_list[3], color=PALETTE["ink"])
            tl = ax.text(7.65, y0 + 0.42, "Steps 4, 5, 6 (open chain)", ha="center", va="center", fontsize=9.2, color=PALETTE["blue_edge"], fontweight="bold", zorder=3)
            tracker.track_text(tl, "linear_steps")
        else:
            _draw_cnot(ax, 6.05, wy_list[0], wy_list[1], color=PALETTE["ink"])
            _draw_cnot(ax, 7.15, wy_list[1], wy_list[2], color=PALETTE["ink"])
            _draw_cnot(ax, 8.25, wy_list[2], wy_list[3], color=PALETTE["ink"])
            _draw_cnot(ax, 9.65, wy_list[3], wy_list[0], color=PALETTE["plum_edge"])
            twrap = ax.text(
                9.65, y0 + 2.65, "wrap\n$q_3\\!\\to\\!q_0$",
                ha="center", va="center", fontsize=9.0, fontweight="bold", color=PALETTE["plum_edge"],
                bbox=dict(boxstyle="round,pad=0.14", fc=PALETTE["white"], ec=PALETTE["plum_edge"], lw=0.8),
                zorder=7,
            )
            tracker.track_text(twrap, "circ_wrap")
            tc = ax.text(7.40, y0 + 0.42, "Steps 4–7 (+ ring wrap CNOT)", ha="center", va="center", fontsize=9.2, color=PALETTE["plum_edge"], fontweight="bold", zorder=3)
            tracker.track_text(tc, "circ_steps")

        _draw_box(
            ax,
            tracker,
            10.95,
            y0 + 0.35,
            9.35,
            4.35,
            title=panel["table_title"],
            body=panel["table_body"],
            edge=panel["edge"],
            fill=PALETTE["white"],
            lw=1.05,
            title_size=9.4,
            body_size=9.1,
            ha="left",
            title_y_frac=0.88,
            body_y_frac=0.41,
            zorder=3,
            label=f"Card_{key}",
        )

    return _save_figure(fig, tracker, "fig03_entanglement_topology_comparison")


# ==============================================================================
# FIGURE 4: SCALARIZED RESOURCE-CONSTRAINED ARCHITECTURE SELECTION ALGORITHM
# ==============================================================================
def build_fig04() -> tuple[Path, Path]:
    fig, ax, tracker = _new_canvas(7.20, 7.50, (0.0, 20.6), (0.0, 21.0))

    _draw_box(
        ax,
        tracker,
        0.30,
        19.35,
        20.00,
        1.35,
        title="Scalarized Resource-Constrained Architecture Selection\n(Deterministic Single-Objective Ranking; Not Pareto Optimization)",
        edge=PALETTE["slate_edge"],
        fill=PALETTE["slate_fill"],
        lw=1.15,
        title_size=9.5,
        zorder=2,
        label="Banner",
    )

    # ---- ROW 1: Candidate Pool -> Canonical Accounting -> Hard Budget Checks ----
    _draw_box(
        ax,
        tracker,
        0.30,
        15.25,
        6.10,
        3.35,
        title="1. Candidate Pool",
        body="12 circuits / seed:\nL in {1, 2, 4, 6} x\n{none, linear, circular}\n(clean-trained QNN weights)",
        edge=PALETTE["blue_edge"],
        fill=PALETTE["blue_fill"],
        title_size=9.4,
        body_size=9.2,
        title_y_frac=0.84,
        body_y_frac=0.38,
        label="Step1_Pool",
    )
    _draw_box(
        ax,
        tracker,
        7.05,
        15.25,
        6.45,
        3.35,
        title="2. Canonical Accounting",
        body="ASAP circuit profiles:\nCNOTs G_2Q (0, 3L, 4L)\nDepth D (3L, 1+5L, 7L)\nTotal G_tot; Params P",
        edge=PALETTE["sky_edge"],
        fill=PALETTE["white"],
        title_size=9.4,
        body_size=9.2,
        title_y_frac=0.84,
        body_y_frac=0.38,
        label="Step2_Acct",
    )
    _draw_box(
        ax,
        tracker,
        14.15,
        15.25,
        6.15,
        3.35,
        title="3. Five Hard Budgets",
        body="n_q <= 4       D <= 35\nCNOT G_2Q <= 24\nG_tot <= 100   Params <= 80",
        edge=PALETTE["teal_edge"],
        fill=PALETTE["teal_fill"],
        lw=1.35,
        title_size=9.4,
        body_size=9.2,
        title_y_frac=0.84,
        body_y_frac=0.38,
        label="Step3_Budget",
    )

    _draw_arrow(ax, (6.44, 16.92), (7.01, 16.92), color=PALETTE["ink"])
    _draw_arrow(ax, (13.54, 16.92), (14.11, 16.92), color=PALETTE["ink"])

    # ---- ROW 1.5: Step 5 Validation Losses & Step 4 Prune Branch ----
    _draw_box(
        ax,
        tracker,
        0.30,
        11.80,
        13.20,
        2.55,
        title="5. Noisy Validation Losses  (20% Val Split Only)",
        body="Evaluate clean L_val(0) and noisy L_val(p) for\np_eff in {0.001, 0.005, 0.015, 0.030}.\nNote: Primary selection uses L_val(p) directly (no Bell proxy).",
        edge=PALETTE["amber_edge"],
        fill=PALETTE["amber_fill"],
        title_size=9.4,
        body_size=9.0,
        title_y_frac=0.81,
        body_y_frac=0.33,
        label="Step5_ValLoss",
    )
    _draw_box(
        ax,
        tracker,
        14.15,
        11.80,
        6.15,
        2.55,
        title="4. Prune Infeasible",
        body="Fail -> Excluded.\n(At 4q: L6_circular has\nD = 42 > 35; 11/12 stay)",
        edge=PALETTE["crimson_edge"],
        fill=PALETTE["crimson_fill"],
        ls="--",
        title_size=9.4,
        body_size=9.1,
        title_y_frac=0.81,
        body_y_frac=0.33,
        label="Step4_Prune",
    )
    _draw_arrow(ax, (17.22, 15.20), (17.22, 14.40), color=PALETTE["crimson_edge"], ls="--")
    tf = ax.text(17.55, 14.80, "Fail", ha="left", va="center", fontsize=9.2, fontweight="bold", color=PALETTE["crimson_edge"])
    tracker.track_text(tf, "Label_Fail")

    _draw_arrow(ax, (14.80, 15.20), (11.20, 14.40), color=PALETTE["teal_edge"], lw=1.4)
    tp = ax.text(
        12.40,
        14.82,
        "Feasible pass",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=PALETTE["teal_edge"],
        bbox=dict(boxstyle="round,pad=0.10", fc=PALETTE["white"], ec="none"),
        zorder=5,
    )
    tracker.track_text(tp, "Label_Pass")

    # ---- ROW 2: Step 6 Normalization & Robustness | Step 7 Scalarized Score ----
    _draw_box(
        ax,
        tracker,
        0.30,
        7.30,
        9.55,
        3.85,
        title="6. Normalization & Robustness Loss",
        body="G_norm = min(1, G_2Q / 24)\nD_norm = min(1, D / 35)\n$R(a,p) = \\frac{|L_{\\mathrm{val}}(p) - L_{\\mathrm{val}}(0)|}{|L_{\\mathrm{val}}(0)| + 10^{-6}}$",
        edge=PALETTE["plum_edge"],
        fill=PALETTE["plum_fill"],
        title_size=9.4,
        body_size=9.0,
        title_y_frac=0.86,
        body_y_frac=0.38,
        label="Step6_Norm",
    )
    _draw_box(
        ax,
        tracker,
        10.45,
        7.30,
        9.85,
        3.85,
        title="7. Scalarized Objective Function",
        body="Evaluate scalarized score for each candidate:\n$J(a,p)=L_{\\mathrm{val}}(p)+0.15G_{\\mathrm{norm}}+0.10D_{\\mathrm{norm}}+0.20R$\nBenchmarked vs. fixed, noise-unaware,\nbudget-only, unconstrained & heuristic rules.",
        edge=PALETTE["teal_edge"],
        fill=PALETTE["white"],
        lw=1.45,
        title_size=9.4,
        body_size=9.0,
        title_y_frac=0.86,
        body_y_frac=0.39,
        label="Step7_Obj",
    )

    _draw_arrow(ax, (5.00, 11.95), (5.00, 11.20), color=PALETTE["amber_edge"], lw=1.4)
    _draw_arrow(ax, (9.89, 9.22), (10.41, 9.22), color=PALETTE["ink"], lw=1.4)

    # ---- ROW 3: Steps 8, 9, 10 ----
    _draw_box(
        ax,
        tracker,
        0.30,
        3.40,
        6.40,
        3.05,
        title="8. Deterministic Argmin",
        body="Sort feasible models by:\n(J, L_val(p), G_2Q, D, arch_id)\nChoose winning a*.",
        edge=PALETTE["blue_edge"],
        fill=PALETTE["blue_fill"],
        lw=1.35,
        title_size=9.4,
        body_size=9.1,
        title_y_frac=0.82,
        body_y_frac=0.36,
        label="Step8_Argmin",
    )
    _draw_box(
        ax,
        tracker,
        7.20,
        3.40,
        6.10,
        3.05,
        title="9. Selection Freeze Gate",
        body="Lock architecture a*,\nweights theta*, and\nfold-local scalers/PCA.",
        edge=PALETTE["crimson_edge"],
        fill=PALETTE["amber_fill"],
        lw=1.6,
        ls="--",
        title_size=9.4,
        body_size=9.1,
        title_y_frac=0.82,
        body_y_frac=0.36,
        label="Step9_Freeze",
    )
    _draw_box(
        ax,
        tracker,
        13.80,
        3.40,
        6.50,
        3.05,
        title="10. Held-Out Evaluation",
        body="Unlock X_test, y_test once.\nReport test Acc, ROC-AUC,\nBCE & resource footprint.",
        edge=PALETTE["crimson_edge"],
        fill=PALETTE["crimson_fill"],
        lw=1.35,
        title_size=9.4,
        body_size=9.1,
        title_y_frac=0.82,
        body_y_frac=0.36,
        label="Step10_Test",
    )

    _draw_arrow(ax, (15.40, 7.25), (3.50, 6.50), color=PALETTE["teal_edge"], lw=1.35, rad=-0.04)
    _draw_arrow(ax, (6.74, 4.92), (7.16, 4.92), color=PALETTE["ink"], lw=1.4)
    _draw_arrow(ax, (13.34, 4.92), (13.76, 4.92), color=PALETTE["crimson_edge"], lw=1.4)

    # ---- STEP 11 BOTTOM CLARITY BAR ----
    _draw_box(
        ax,
        tracker,
        0.30,
        0.25,
        20.00,
        2.70,
        title="11. Methodological Boundaries & Statistical Audit Guarantees",
        body=(
            "• Bell-state ZZ probing is retained strictly as an exploratory calibration analysis,\n"
            "  kept separate from primary objective-adaptive architecture selection.\n"
            "• 10-seed reports separate Banknote (untouched), Moons/Circles (synthetic),\n"
            "  and Breast Cancer (exploratory historical exposure disclosed)."
        ),
        edge=PALETTE["slate_edge"],
        fill=PALETTE["slate_fill"],
        lw=1.15,
        ha="left",
        title_size=9.4,
        body_size=9.0,
        title_y_frac=0.85,
        body_y_frac=0.36,
        label="Step11_Boundaries",
    )
    _draw_arrow(ax, (17.05, 3.35), (17.05, 2.85), color=PALETTE["slate_edge"], lw=1.3)

    return _save_figure(fig, tracker, "fig04_architecture_selection_algorithm")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated = [
        build_fig01(),
        build_fig02(),
        build_fig03(),
        build_fig04(),
    ]
    script_copy = OUT_DIR / Path(__file__).name
    shutil.copy2(__file__, script_copy)
    for pdf_path, png_path in generated:
        print(f"Generated: {pdf_path.name} ({pdf_path.stat().st_size} B), {png_path.name} ({png_path.stat().st_size} B)")
    print(f"Copied script to: {script_copy}")


if __name__ == "__main__":
    main()
