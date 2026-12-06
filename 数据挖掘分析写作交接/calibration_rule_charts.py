import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Arc, PathPatch, Rectangle, Wedge
from matplotlib.path import Path as PlotPath
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import ScaledTranslation

from chart_layouts import style


HERE = Path(__file__).resolve().parent
FIG_WIDTH_MM = 160
SIDE_IN = FIG_WIDTH_MM / 25.4
INK = "#182c3d"
MUTED = "#4e6273"
GRID = "#e0e7e9"
NAVY = "#345570"
TEAL = "#097b79"
TEAL_DARK = "#15565a"
TEAL_LIGHT = "#e9f4f1"
ORANGE = "#b15a30"
BIN_COLORS = ("#e0e7ee", "#cbd9e4", "#adbfce", "#8ca6ba", "#627f9a", "#4ca69b", "#136967")
CALIBRATION_BIN_COLORS = ("#edf3f9", "#dfeaf5", "#cedff0", "#b7cfe6", "#9cbadd", "#98c4b1", "#71a893")
RAW_ERROR_COLOR = "#4a597a"
PLATT_ERROR_COLOR = "#3e7568"


def configure_fonts():
    style()
    plt.rcParams.update({
        "font.size": 8.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#9eadb8",
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 5,
        "ytick.major.pad": 5,
        "axes.labelpad": 8,
        "grid.color": GRID,
        "grid.linewidth": 0.55,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


def panel_header(ax, letter, gap=10):
    offset = ScaledTranslation(0, gap / 72, ax.figure.dpi_scale_trans)
    ax.text(0, 1, letter, transform=ax.transAxes + offset, va="baseline", fontsize=12)


def holdout(evidence, filename):
    table = pd.read_csv(evidence / filename)
    return table.loc[table["window"].eq("holdout")].copy()


def daily_floating_bars(ax, daily):
    counts = daily["n"].to_numpy()
    residual = daily[["raw_error_pp", "platt_error_pp"]].to_numpy()
    boundaries = 100 * np.r_[0, counts.cumsum()] / counts.sum()
    week_bounds = boundaries[::7]
    for week, (start, end) in enumerate(zip(week_bounds[:-1], week_bounds[1:])):
        if week % 2 == 0:
            ax.axvspan(start, end, color="#f4f7fa", lw=0, zorder=0)
        ax.text((start + end) / 2, 1.80, str(week + 1), ha="center", va="center", fontsize=8.4, color=MUTED)
    ax.axhline(0, color="#91a1ad", lw=0.74, zorder=1)
    for start, end, (original, calibrated) in zip(boundaries[:-1], boundaries[1:], residual):
        separation = 0.09 * (end - start)
        fill = "#abc7e0" if abs(calibrated) <= abs(original) else "#eed39e"
        low, high = sorted((original, calibrated))
        ax.add_patch(Rectangle((start + separation, low), end - start - 2 * separation, high - low,
                               fc=fill, ec="none", zorder=2))
        ax.hlines(original, start + separation, end - separation, color=RAW_ERROR_COLOR, lw=0.98, zorder=3)
        ax.hlines(calibrated, start + separation, end - separation, color=PLATT_ERROR_COLOR, lw=0.98, zorder=3)
    ax.set(xlim=(0, 100), ylim=(-2.75, 2.07), xlabel="留出交易累计占比（%）", ylabel="逐日偏差（百分点）")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([-2, -1, 0, 1])
    ax.grid(axis="y", alpha=0.8)
    panel_header(ax, "a")


def distribution_ribbon(ax, start, end, left_band, right_band, color):
    low_left, high_left = left_band
    low_right, high_right = right_band
    near, far = start + 0.37 * (end - start), start + 0.63 * (end - start)
    vertices = [(start, low_left), (near, low_left), (far, low_right), (end, low_right),
                (end, high_right), (far, high_right), (near, high_left), (start, high_left), (start, low_left)]
    codes = [PlotPath.MOVETO, *([PlotPath.CURVE4] * 3), PlotPath.LINETO,
             *([PlotPath.CURVE4] * 3), PlotPath.CLOSEPOLY]
    ax.add_patch(PathPatch(PlotPath(vertices, codes), facecolor=color, edgecolor="white", linewidth=0.30))


def risk_composition(ax, raw, header_gap=6, *, square=False):
    columns = ["n", "fraud"]
    shares = raw[columns].div(raw[columns].sum()).to_numpy() * 100
    bounds = np.vstack([np.zeros(2), shares.cumsum(axis=0)])
    start, end = 0.08, 0.84
    label_x = end + 0.05 * (end - start) if square else 0.93
    colors = CALIBRATION_BIN_COLORS if square else BIN_COLORS
    high_risk_label = PLATT_ERROR_COLOR if square else TEAL_DARK
    for offset, color in enumerate(colors):
        left_band = bounds[offset:offset + 2, 0]
        right_band = bounds[offset:offset + 2, 1]
        distribution_ribbon(ax, start, end, left_band, right_band, color)
        ax.text(label_x, right_band.mean(), str(offset + 1), ha="center", va="center", fontsize=8.3,
                color=high_risk_label if offset >= 5 else MUTED)
    ax.set(xlim=(start, end) if square else (-0.025, 1), ylim=(0, 100),
           xticks=[start + 0.08, end - 0.08], xticklabels=["全部交易", "欺诈交易"], yticks=[0, 25, 50, 75, 100])
    ax.tick_params(axis="x", pad=4)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.spines["bottom"].set_visible(False)
    if square:
        ax.spines["left"].set_visible(False)
    panel_header(ax, "b", gap=header_gap)


def calibration_tables(evidence):
    bins = holdout(evidence, "calibration_bins.csv")
    raw = bins.loc[bins["calibration"].eq("raw")].set_index("bin").sort_index()
    platt = bins.loc[bins["calibration"].eq("platt")].set_index("bin").sort_index()
    counts = ["n", "fraud"]
    if list(raw.index) != list(range(1, 8)) or not raw[counts].equals(platt[counts]):
        raise ValueError("Expected seven shared raw and Platt risk bins with identical counts.")
    metrics = holdout(evidence, "calibration_metrics.csv").set_index("calibration")
    if not metrics.index.is_unique or not raw[counts].sum().eq(metrics.loc["raw", counts]).all():
        raise ValueError("The calibration bins and holdout metrics have different totals.")
    return raw, platt


def calibration_figure(evidence):
    raw, _ = calibration_tables(evidence)
    daily = pd.read_csv(evidence / "calibration_daily.csv", float_precision="round_trip")
    columns = ["n", "fraud"]
    if (list(daily["day"]) != list(range(1, 43)) or not daily["n"].gt(0).all()
            or not daily[columns].sum().eq(raw[columns].sum()).all()):
        raise ValueError("The daily and risk-bin tables must cover the same 42-day holdout.")
    fig = plt.figure(figsize=(SIDE_IN, SIDE_IN))
    grid = fig.add_gridspec(1000, 1000, left=0, right=1, bottom=0, top=1, hspace=0, wspace=0)
    error_axis = fig.add_subplot(grid[305:695, 105:495])
    composition_axis = fig.add_subplot(grid[305:695, 572:962])
    daily_floating_bars(error_axis, daily)
    risk_composition(composition_axis, raw, header_gap=10, square=True)
    error_axis.set_xlabel(error_axis.get_xlabel(), fontsize=9.5)
    error_axis.set_ylabel(error_axis.get_ylabel(), fontsize=9.5)
    for plot in (error_axis, composition_axis):
        plot.tick_params(labelsize=9.1)
    return fig


def rule_sectors(ax, rules, prevalence):
    ax.set(xlim=(-1.17, 1.17), ylim=(-1.17, 1.17), aspect="equal")
    ax.set_axis_off()
    inner, outer = .28, .94
    start, span = 109, 322
    boundaries = start + span * np.r_[0, rules.n.cumsum()] / rules.n.sum()

    def radius(proportion):
        return np.sqrt(inner**2 + proportion * (outer**2 - inner**2))

    def sector(begin, end, edge, color):
        ax.add_patch(Wedge((0, 0), edge, begin, end, width=edge - inner, fc=color, ec="none"))

    def ring(proportion, color, linestyle, linewidth):
        diameter = 2 * radius(proportion)
        ax.add_patch(Arc((0, 0), diameter, diameter, theta1=start, theta2=start + span,
                         color=color, lw=linewidth, ls=linestyle, zorder=3))

    for rule, begin, end in zip(rules.itertuples(), boundaries[:-1], boundaries[1:]):
        sector(begin, end, outer, "#e8eef3")
        sector(begin, end, radius(rule.precision), "#88b9ae")
        angle = np.deg2rad((begin + end) / 2)
        ax.text(1.055 * np.cos(angle), 1.055 * np.sin(angle), rule.Index,
                ha="center", va="center", color=INK, fontsize=7.4)
    for level in (.25, .5, .75, 1):
        ring(level, "white", "solid", .65)
        ax.text(0, radius(level), f"{level:.0%}", ha="center", va="center", fontsize=6.9, color=MUTED)
    ring(prevalence, "#62778a", (0, (2.1, 1.9)), .63)
    for edge in boundaries[1:-1]:
        angle = np.deg2rad(edge)
        ax.plot([inner * np.cos(angle), outer * np.cos(angle)], [inner * np.sin(angle), outer * np.sin(angle)],
                color="white", lw=.7, zorder=3)
    for rule, begin, end in zip(rules.itertuples(), boundaries[:-1], boundaries[1:]):
        angle = (begin + end) / 2
        radians = np.deg2rad(angle)
        low, high = radius(np.array([rule.precision_lo, rule.precision_hi]))
        ax.plot([low * np.cos(radians), high * np.cos(radians)], [low * np.sin(radians), high * np.sin(radians)],
                color=NAVY, lw=.75, zorder=4)
        cap = min(2.2, .22 * (end - begin))
        for edge in (low, high):
            ax.add_patch(Arc((0, 0), 2 * edge, 2 * edge, theta1=angle - cap, theta2=angle + cap,
                             color=NAVY, lw=.75, zorder=4))
    panel_header(ax, "a")


def treemap_tiles(records, bounds):
    if len(records) == 1:
        yield records[0], bounds
        return
    widths = np.array([record.n for record in records])
    fractions = widths.cumsum()[:-1] / widths.sum()
    split = np.abs(fractions - .5).argmin()
    share = fractions[split]
    left, bottom, width, height = bounds
    if width >= height:
        first = (left, bottom, width * share, height)
        second = (left + width * share, bottom, width * (1 - share), height)
    else:
        first = (left, bottom + height * (1 - share), width, height * share)
        second = (left, bottom, width, height * (1 - share))
    yield from treemap_tiles(records[:split + 1], first)
    yield from treemap_tiles(records[split + 1:], second)


def product_treemaps(ax, products):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    palette = ("#e9ca91", "#d7e5f0", "#a9cfc5", "#77b1a6")
    frames = {
        "C": (.007, .532, .986, .422),
        "H": (.007, .299, .479, .178),
        "R": (.514, .299, .479, .178),
        "S": (.007, .066, .479, .178),
        "W": (.514, .066, .479, .178),
    }
    for product, bounds in frames.items():
        rows = products.loc[products["product"].eq(product) & products["n"].gt(0)]
        rows = rows.sort_values(["n", "rule_id"], ascending=[False, True])
        left, bottom, width, height = bounds
        ax.text(left, bottom + height + .012, f"{product}  ·  {rows.n.sum():,}",
                ha="left", va="bottom", color=MUTED, fontsize=7.4)
        for record, (tile_x, tile_y, tile_width, tile_height) in treemap_tiles(list(rows.itertuples()), bounds):
            shade = palette[np.searchsorted([1, 2, 4], record.lift, side="right")]
            ax.add_patch(Rectangle((tile_x, tile_y), tile_width, tile_height,
                                   fc=shade, ec="white", lw=.56))
            if tile_width >= .135 and tile_height >= .108:
                label = f"{record.rule_id}  {record.lift:.2f}×" if tile_width >= .228 else f"{record.rule_id}\n{record.lift:.2f}×"
            elif tile_width >= .074 and tile_height >= .046:
                label = record.rule_id
            else:
                continue
            ax.text(tile_x + tile_width / 2, tile_y + tile_height / 2, label,
                    ha="center", va="center", fontsize=7.1,
                    fontweight="bold" if record.rule_id == "R07" else "normal", linespacing=1.12)
    for xpos, color, label in zip((.010, .235, .485, .735), palette, ("<1×", "1–<2×", "2–<4×", "≥4×")):
        ax.add_patch(Rectangle((xpos, .007), .043, .026, fc=color, ec="none"))
        ax.text(xpos + .057, .02, label, va="center", ha="left", fontsize=7.1)
    panel_header(ax, "b")


def rule_figure(evidence):
    rules = holdout(evidence, "rules_summary.csv").set_index("rule_id").sort_index()
    if list(rules.index) != [f"R{number:02d}" for number in range(1, 8)]:
        raise ValueError("Expected one holdout summary per frozen rule, R01 through R07.")
    products = pd.read_csv(evidence / "rules_products.csv")
    totals = products[["product", "product_n", "product_fraud"]].drop_duplicates()
    if totals["product"].duplicated().any() or products.duplicated(["rule_id", "product"]).any():
        raise ValueError("Expected one set of denominators per product and one row per rule-product pair.")
    if set(totals["product"]) != {"C", "H", "R", "S", "W"} or not totals["product_n"].gt(0).all():
        raise ValueError("Expected five observed product groups.")
    columns = ["n", "fraud"]
    pd.testing.assert_frame_equal(products.groupby("rule_id")[columns].sum(), rules[columns])
    active = products.loc[products["n"].gt(0)]
    np.testing.assert_allclose(active.lift, (active.fraud / active.n) / (active.product_fraud / active.product_n))
    prevalence = totals["product_fraud"].sum() / totals["product_n"].sum()
    fig = plt.figure(figsize=(SIDE_IN, SIDE_IN))
    grid = fig.add_gridspec(1000, 1000, left=0, right=1, bottom=0, top=1, hspace=0, wspace=0)
    rule_sectors(fig.add_subplot(grid[285:715, 45:475]), rules, prevalence)
    product_treemaps(fig.add_subplot(grid[285:715, 535:965]), products)
    return fig


def export_figure(source, output, name, render, audit_dir=None):
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        configure_fonts()
        fig = render(source)
        try:
            if audit_dir:
                from audit_panel_alignment import require_matplotlib_panel_alignment
                require_matplotlib_panel_alignment(
                    fig, json_out=audit_dir / f"{name}.alignment.json", require_panel_labels=True, strict=True,
                )
                print(f"{name}: panel alignment passed")
            fig.savefig(output / f"{name}.png", dpi=600, facecolor="white")
            fig.savefig(output / f"{name}.pdf", facecolor="white")
            fig.savefig(output / f"{name}.svg", facecolor="white")
        finally:
            plt.close(fig)


def plot_calibration(source, output, audit_dir=None):
    export_figure(source, output, "02_calibration_error", calibration_figure, audit_dir)


def plot_rule_composition(source, output, audit_dir=None):
    export_figure(source, output, "03_rule_product_flow", rule_figure, audit_dir)


def main():
    parser = argparse.ArgumentParser(description="Render the calibration and association-rule figure candidates.")
    parser.add_argument("--source", type=Path, default=HERE / "evidence")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--audit-tools", type=Path)
    args = parser.parse_args()
    if bool(args.audit_dir) != bool(args.audit_tools):
        parser.error("--audit-dir and --audit-tools must be provided together")
    if args.audit_dir:
        args.audit_dir.mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(args.audit_tools))

    args.out.mkdir(parents=True, exist_ok=True)
    plot_calibration(args.source, args.out, args.audit_dir)
    plot_rule_composition(args.source, args.out, args.audit_dir)


if __name__ == "__main__":
    main()
