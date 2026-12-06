"""Render the six statistical figures from the exported CSV tables."""
import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm, to_rgb
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import offset_copy
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parent
WIDTH = 180 / 25.4
P = ["W", "C", "R", "H", "S"]
INK = "#273c46"
TEAL = "#397d87"
MINT = "#c6e1df"
RUST = "#ad6549"
PEACH = "#edcfbb"
PLUM = "#795a83"
SLATE = "#708697"
SLATEP = "#dce7eb"
RULE = "#aab8bd"
PRODUCT_COLORS = dict(zip(P, [TEAL, "#c37b5c", "#8d73a0", "#6f907a", "#b18291"]))
DEVICE_COLORS = {"C": "#a65736", "H": "#3d7260", "R": "#4b6097", "S": "#963e68"}
plt.rcParams.update({
    "font.family": ["Arial", "DengXian"], "font.size": 9.0, "axes.labelsize": 9.5,
    "axes.titlesize": 9.3, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "axes.linewidth": .70, "axes.spines.right": False, "axes.spines.top": False,
    "xtick.labelsize": 8.3, "ytick.labelsize": 8.3, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.size": 3.0, "ytick.major.size": 3.0,
    "xtick.major.width": .65, "ytick.major.width": .65, "text.color": INK,
    "legend.fontsize": 8.7, "legend.frameon": False, "legend.labelspacing": .40,
    "legend.handlelength": 1.55, "lines.linewidth": 1.3,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white",
})


def read(name):
    return pd.read_csv(ROOT / "绘图源数据" / f"{name}.csv", encoding="utf-8-sig")


def full(name):
    return read(name).query("period == 'full'")


def portfolio_rate():
    return full("00_baseline").rate.item()


def row_layout(n, height, bottom=.20, top=.83, left=.11, right=.98, gap=.34):
    fig, axes = plt.subplots(1, n, figsize=(WIDTH, height),
                             gridspec_kw={"left": left, "right": right, "top": top,
                                          "bottom": bottom, "wspace": gap})
    return fig, axes


def title(ax, letter, name, pad=7):
    transform = offset_copy(ax.transAxes, fig=ax.figure, y=pad, units="points")
    artist = ax.text(0, 1, letter, transform=transform, fontweight="bold", fontsize=9.2)
    artist.set_gid("panel-label")
    ax.set_title(name, loc="center", pad=pad)
    ax.set_gid(letter)


def hpct(ax, maxval=1, axis="x"):
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_formatter(PercentFormatter(maxval, decimals=0))


def reference(ax, value, axis="x"):
    method = ax.axvline if axis == "x" else ax.axhline
    method(value, lw=.7, color=RULE, ls=(0, (3, 2)), zorder=0)


def fig1():
    fig, a = plt.subplots(figsize=(WIDTH, 6.23))
    fig.subplots_adjust(left=.125, right=.966, bottom=.153, top=.915)
    hist = read("01_product_log_hist")
    quantiles = read("01_product_quantiles").set_index(["ProductCD", "label"])
    styles = [(0, -1, TEAL, MINT, "-"), (1, 1, RUST, PEACH, (0, (4, 2)))]
    for x, product in enumerate(P):
        curves = []
        for label, direction, color, fill, line_style in styles:
            group = hist.loc[hist.ProductCD.eq(product) & hist.label.eq(label)]
            log_amount = group[["left", "right"]].mean(axis=1).to_numpy()
            density = gaussian_filter1d(group.density, 1, mode="constant")
            observed = np.flatnonzero(group.n_bin.to_numpy())
            support = slice(observed[0], observed[-1] + 1)
            curves.append((label, direction, color, fill, line_style,
                           log_amount[support], density[support]))
        peak = max(curve[-1].max() for curve in curves)
        for label, direction, color, fill, line_style, log_amount, density in curves:
            outer = x + direction * .425 * density / peak
            summary = quantiles.loc[product, label]
            a.fill_betweenx(log_amount, x, outer, color=fill, alpha=.86, lw=0)
            a.plot(outer, log_amount, color=color, lw=1.0, ls=line_style)
            center = x + direction * .077
            quants = np.log10(summary[["p10", "q1", "median", "q3", "p90"]].astype(float))
            a.vlines(center, quants.p10, quants.p90, color=color, lw=.80, zorder=4)
            a.hlines([quants.p10, quants.p90], center-.023, center+.023, color=color, lw=.75, zorder=4)
            a.add_patch(Rectangle((center-.033, quants.q1), .066, quants.q3-quants.q1,
                                  facecolor="white", edgecolor=color, lw=.90, zorder=5))
            a.hlines(quants["median"], center-.033, center+.033, color=color, lw=1.17, zorder=6)
    a.set(xlim=(-.54, 4.54), ylim=(-.68, 4.61), xlabel="产品代码",
          ylabel="交易金额（美元，对数刻度）")
    a.set_xticks(np.arange(5), P)
    a.set_yticks([np.log10(.25), 0, 1, 2, 3, 4], ["0.25", "1", "10", "100", "1,000", "10,000"])
    a.legend(handles=[Patch(fc=MINT, ec=TEAL, lw=.8, label="非欺诈"),
                      Patch(fc=PEACH, ec=RUST, lw=.8, label="欺诈")],
             loc="upper center", bbox_to_anchor=(.5, -.10), ncol=2, columnspacing=1.9)
    return fig, [a]


def fig2():
    fig, (a, b) = row_layout(2, 3.90, left=.096, right=.978, bottom=.140, top=.860, gap=.28)
    title(a, "a", "")
    title(b, "b", "")
    t = full("02_product").set_index("ProductCD").loc[P]
    metrics = ["n_share", "k_share", "fraud_amount_share"]
    bottom = np.zeros(3)
    for prod in P:
        values = t.loc[prod, metrics].to_numpy(dtype=float)
        a.bar(np.arange(3), values, bottom=bottom, width=.55, color=PRODUCT_COLORS[prod],
              alpha=.69, edgecolor="white", lw=.72)
        bottom += values
    a.set(xlim=(-.5, 2.5), ylim=(0, 1), ylabel="产品构成")
    a.set_xticks(np.arange(3), ["交易笔数", "欺诈笔数", "欺诈金额"])
    a.set_yticks([0, .25, .50, .75, 1])
    hpct(a, axis="y")
    a.legend(handles=[Patch(fc=PRODUCT_COLORS[p], ec="white", alpha=.78, label=p) for p in P],
             loc="lower center", bbox_to_anchor=(.50, 1.038), ncol=5,
             columnspacing=1.05, handlelength=1.05)
    t = full("02_product_card")
    w = read("02_card_week")
    rows = np.arange(5)
    reference(b, portfolio_rate(), "y")
    for key, label, delta, dark, fill, marker in [
            ("debit", "借记卡", -.20, TEAL, MINT, "o"),
            ("credit", "信用卡", .20, RUST, PEACH, "^")]:
        q = t.loc[t.card6.eq(key)].set_index("ProductCD").loc[P]
        x = rows + delta
        b.bar(x, q.rate, width=.365, fc=fill, ec=dark, lw=.60, alpha=.83, zorder=1)
        for i, prod in enumerate(P):
            weeks = w.loc[w.ProductCD.eq(prod) & w.card6.eq(key)].sort_values("week")
            jitter = .135 * np.sin(weeks.week.to_numpy() * 2.399963)
            b.scatter(x[i] + jitter, weeks.rate, s=15, marker=marker, fc=dark,
                      ec="white", lw=.26, alpha=.60, zorder=3)
        b.vlines(x, q.lo, q.hi, color=INK, lw=.82, zorder=5)
        b.scatter(x, q.rate, s=24, marker=marker, fc=dark, ec="white", lw=.62, zorder=6)
    b.set(xlim=(-.53, 4.53), ylim=(0, w.rate.max()*1.08),
          xlabel="产品代码", ylabel="欺诈率")
    b.set_xticks(rows, P)
    b.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
    hpct(b, axis="y")
    b.legend(handles=[Patch(fc=MINT, ec=TEAL, lw=.65, label="借记卡"),
                      Patch(fc=PEACH, ec=RUST, lw=.65, label="信用卡")],
             loc="lower center", bbox_to_anchor=(.50, 1.038), ncol=2, columnspacing=1.65)
    return fig, [a, b]


def draw_weekly_curve(ax, weeks, series, color, band_color, band_alpha,
                      line_width, marker_size, marker_edge=0):
    weeks = np.asarray(weeks)
    dense = np.linspace(weeks[0], weeks[-1], 24*(len(weeks)-1)+1)
    values = PchipInterpolator(weeks, series[["lo", "rate", "hi"]].to_numpy())(dense)
    lo, rate, hi = values.T
    if not np.all((lo <= rate) & (rate <= hi)):
        raise ValueError("Interpolated weekly rate is outside its confidence band.")
    ax.fill_between(dense, lo, hi, color=band_color, alpha=band_alpha, lw=0)
    ax.plot(dense, rate, color=color, lw=line_width)
    ax.plot(weeks, series.rate, color=color, ls="none", marker="o", ms=marker_size,
            mec="white", mew=marker_edge, zorder=3)
    return dense


def fig3():
    fig, matrix = plt.subplots(2, 3, sharex=True, figsize=(WIDTH, WIDTH*.91))
    fig.subplots_adjust(left=.103, right=.969, top=.877, bottom=.156, wspace=.38, hspace=.29)
    observed_color = "#3e4d8f"
    interval_color = "#dce3f6"
    mix_color = "#9d631b"
    total = read("03_week").sort_values("week")
    product = read("03_week_product").sort_values("week")
    panels = list(matrix.flat)
    for index, (ax, item) in enumerate(zip(panels, ["总体", *P])):
        title(ax, "abcdef"[index], item, pad=5)
        ax.set(xlim=(.75, 26.25), xticks=[1, 9, 17, 26], axisbelow=True)
        ax.yaxis.grid(color="#e7edef", lw=.55)
        if index == 0:
            dense = draw_weekly_curve(ax, total.week, total, observed_color, interval_color,
                                      .74, 1.65, 2.8)
            ax.plot(dense, PchipInterpolator(total.week, total.standardized)(dense),
                    color=mix_color, lw=1.3, ls=(0, (4, 2)))
            ax.set(ylim=(.015, .058), yticks=[.02, .03, .04, .05])
            hpct(ax, axis="y")
        else:
            series = product.loc[product.ProductCD.eq(item)]
            color = PRODUCT_COLORS[item]
            draw_weekly_curve(ax, series.week, series, color, color, .26, 1.48, 2.5, .3)
            ax.set_ylim(max(0, series.lo.min()-.007), series.hi.max()+.007)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    for ax in panels[:3]:
        ax.tick_params(axis="x", bottom=False)
    fig.supylabel("周欺诈率", x=.019, fontsize=9.5)
    fig.supxlabel("相对周", x=.538, y=.098, fontsize=9.5)
    fig.legend(handles=[Line2D([], [], color=observed_color, lw=1.35, marker="o", ms=3.4,
                               label="周观察率"),
                        Line2D([], [], color=mix_color, lw=1.3, ls=(0, (4, 2)),
                               label="固定产品构成率"),
                        Patch(fc=interval_color, alpha=.74, label="95% Wilson 区间")],
               loc="upper center", bbox_to_anchor=(.535, .982), ncol=3, columnspacing=1.35)
    return fig, panels


def export_device_daily(source):
    raw = pd.read_parquet(source, columns=["ElapsedDay", "ProductCD", "HasIdentity", "DeviceType", "isFraud"])
    matched = raw.loc[raw.HasIdentity.eq(1) & raw.DeviceType.isin(["desktop", "mobile"])]
    day = matched.groupby(["ProductCD", "ElapsedDay", "DeviceType"], observed=True).isFraud.agg(
        n="size", k="sum").reset_index()
    day["rate"] = day.k/day.n
    day.to_csv(ROOT / "绘图源数据" / "04_device_day.csv", index=False, encoding="utf-8-sig")


def draw_device_ridges(ax, differences, limits):
    grid = np.linspace(*limits, 601)
    bandwidth = 4.5
    densities = {}
    for product in DEVICE_COLORS:
        sample = differences.loc[product].to_numpy()
        distance = (grid[:, None]-sample)/bandwidth
        densities[product] = np.exp(-.5*distance**2).mean(axis=1)/(bandwidth*np.sqrt(2*np.pi))
    peak = max(density.max() for density in densities.values())
    for row, product in enumerate(reversed(DEVICE_COLORS)):
        color = DEVICE_COLORS[product]
        ridge = row+densities[product]/peak*.94
        ax.hlines(row, *limits, color="#e7edef", lw=.66, zorder=1)
        ax.fill_between(grid, row, ridge, fc=color, alpha=.24, lw=0, zorder=2)
        ax.plot(grid, ridge, color=color, lw=1.48, zorder=3)
    ax.set(xlim=limits, ylim=(-.14, 4.07),
           yticks=np.arange(len(DEVICE_COLORS))+.13, yticklabels=list(reversed(DEVICE_COLORS)),
           xlabel="移动端减桌面端（百分点）", ylabel="产品代码")
    ax.tick_params(axis="y", length=0, pad=6)
    ax.spines["left"].set_visible(False)


def fig4():
    fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(WIDTH, 224/25.4))
    fig.subplots_adjust(left=.111, right=.959, top=.945, bottom=.083, hspace=.24)
    day = read("04_device_day")
    paired = (day.loc[day.n.ge(20)].pivot(index=["ProductCD", "ElapsedDay"], columns="DeviceType",
                                          values="rate").dropna(subset=["desktop", "mobile"]))
    differences = (paired.mobile-paired.desktop)*100
    title(a, "a", "")
    title(b, "b", "")
    for row, (product, color) in enumerate(DEVICE_COLORS.items()):
        values = differences.loc[product].sort_index().to_numpy()
        q10, q25, median, q75, q90 = np.quantile(values, [.10, .25, .50, .75, .90])
        a.fill_between([q10, q90], row-.32, row+.32, color=color, alpha=.10, lw=0)
        a.fill_between([q25, q75], row-.32, row+.32, color=color, alpha=.21, lw=0)
        offsets = (((np.arange(len(values))+.5)*.61803398875) % 1-.5)*.51
        a.scatter(values, row+offsets, fc=color, alpha=.62, s=13, lw=0, zorder=3)
        a.vlines(median, row-.35, row+.35, color=color, lw=1.55, zorder=4)
    a.set(ylim=(3.57, -.57), yticks=range(4), yticklabels=list(DEVICE_COLORS),
          ylabel="产品代码")
    a.tick_params(axis="x", bottom=False)
    a.tick_params(axis="y", length=0)
    pad = (differences.max()-differences.min())*.045
    draw_device_ridges(b, differences, (differences.min()-pad, differences.max()+pad))
    b.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=8))
    print("Paired device days:", differences.groupby(level="ProductCD").size().to_dict(), flush=True)
    return fig, [a, b]


def draw_abc_hexagon(ax, position, shares, palettes, labels=()):
    angles = np.deg2rad([90, 30, -30, -90, -150, 150])
    vertices = np.column_stack([np.cos(angles), np.sin(angles)])
    center = np.asarray(position)
    for first, amounts, palette in zip([0, 2, 4], shares.T, palettes):
        u, v = vertices[first], vertices[(first+2) % 6]
        edges = np.r_[0, amounts.cumsum()]
        for low, high, color in zip(edges[:-1], edges[1:], palette):
            if np.isclose(low, high, atol=1e-12):
                continue
            shape = [low*u, high*u, high*u+v, low*u+v]
            ax.add_patch(Polygon(center+shape, fc=color, ec="white", lw=.73))
    for first, label in zip([0, 2, 4], labels):
        label_position = center+.66*(vertices[first]+vertices[(first+2) % 6])
        ax.text(*label_position, label, ha="center", va="center", fontsize=8.5,
                fontweight="normal", zorder=4)
    ax.add_patch(Polygon(center+vertices, fc="none", ec="#d9dfe9", lw=.58, zorder=3))


def fig5():
    fig, ax = plt.subplots(figsize=(WIDTH, 6.65))
    fig.subplots_adjust(left=.06, right=.94, top=.946, bottom=.094)
    groups = read("05_abc_product").query("period == 'validation'")
    overall = read("05_abc_period").query("period == 'validation'").assign(ProductCD="总体")
    measures = ["n_share", "k_share", "fraud_amount_share"]
    summary = pd.concat([groups, overall]).set_index(["ProductCD", "abc"])
    base = np.array([to_rgb(color) for color in ["#88baaa", "#afa2ce", "#dfbf7e"]])
    pale = .54*base+.46
    neutral = to_rgb("#eef1f4")
    palettes = [(dark, light, neutral) for dark, light in zip(base, pale)]
    angles = np.deg2rad([120, 60, 180, 0, 240, 300])
    positions = np.vstack([[0., 0.], 2.13*np.column_stack([np.cos(angles), np.sin(angles)])])
    for product, (x, y) in zip(["总体", *P], positions):
        shares = summary.loc[product].reindex(["A", "B", "C"])[measures].to_numpy()
        if not np.allclose(shares.sum(axis=0), 1.):
            raise ValueError(f"ABC shares for {product} do not sum to 100%.")
        draw_abc_hexagon(ax, (x, y), shares, palettes)
        ax.text(x, y-1.11, product, ha="center", va="center",
                fontsize=10.2, fontweight="normal")

    guide_x, guide_y = positions[-1]
    guide_shares = np.vstack([np.ones(3), np.zeros((2, 3))])
    draw_abc_hexagon(ax, (guide_x, guide_y), guide_shares, palettes,
                     ("复核交易", "欺诈笔数", "欺诈金额"))
    ax.text(guide_x, guide_y-1.11, "指标位置", ha="center", va="center", fontsize=9.2)
    band_legend = [tuple(Patch(fc=color, ec="none") for color in colors)
                   for colors in (base, pale)]
    band_legend.append(Patch(fc=neutral, ec="#d9dfe9", lw=.55))
    fig.legend(handles=band_legend, labels=["A 档", "B 档", "C 档"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=.15)},
               loc="lower center", bbox_to_anchor=(.50, .030), ncol=3,
               handlelength=3.0, handletextpad=.50, columnspacing=1.4)
    ax.set(aspect="equal", xlim=(-3.38, 3.38), ylim=(-3.19, 3.18))
    ax.axis("off")
    return fig, [ax]


def fig6():
    fig, (a, b) = row_layout(2, 5.86, left=.065, right=.988, bottom=.219, top=.803, gap=.105)
    order = read("06_order")
    lnk = read("06_linkage").to_numpy()
    rho = read("06_correlations")
    labels = order.feature.tolist()
    short = ["金额" if s == "TransactionAmt" else s for s in labels]
    def matrix(col):
        return rho.pivot(index="row", columns="col", values=col).loc[labels, labels].to_numpy()

    n = len(labels)
    rr = matrix("rho_fit")
    delta = matrix("delta").copy()
    np.fill_diagonal(delta, np.nan)
    palette = LinearSegmentedColormap.from_list("rose_teal",
                ["#b66e5b", "#edc9b9", "#fbfaf7", "#b8deda", "#43808b"])
    palette.set_bad("#eeeeee")
    maps = []
    lim = max(.20, np.ceil(np.nanmax(np.abs(delta)) * 10) / 10)
    edges = np.arange(n + 1) - .5
    for ax, mat, limi in [(a, rr, 1), (b, delta, lim)]:
        maps.append(ax.pcolormesh(edges, edges, mat, cmap=palette, antialiased=False,
                                  norm=TwoSlopeNorm(vmin=-limi, vcenter=0, vmax=limi)))
        ax.set_xticks(np.arange(n), short, rotation=90, ha="center", rotation_mode="default")
        ax.set_xlim(-.5, n - .5)
        ax.set_ylim(n - .5, -.5)
        ax.xaxis.set_tick_params(length=0, labelsize=7.0, pad=3)
        ax.yaxis.set_tick_params(length=0, labelsize=7.6, pad=3)
        ax.spines[:].set_visible(False)
        fam = ax.inset_axes([0, 1.012, 1, .026])
        family_id = order.family.map({"C": 0, "D": 1, "Amount": 2})
        fam.pcolormesh([family_id], cmap=ListedColormap([TEAL, PLUM, RUST]),
                       vmin=0, vmax=2, antialiased=False)
        fam.axis("off")
    a.set_yticks(np.arange(n), short)
    b.set_yticks(np.arange(n), short)
    a.set_gid("a")
    b.set_gid("b")
    title_text = [("a", "早期秩相关系数 ρ"), ("b", "秩相关变化（后段减早期）")]
    for ax, (letter, desc) in zip([a, b], title_text):
        artist = ax.text(0, 1.225, letter, transform=ax.transAxes, fontweight="bold", fontsize=9.2)
        artist.set_gid("panel-label")
        ax.text(.5, 1.225, desc, ha="center", transform=ax.transAxes, fontsize=9.3)
    for ax in (a, b):
        tree = ax.inset_axes([0, 1.04, 1, .167])
        dendrogram(lnk, ax=tree, no_labels=True, color_threshold=0,
                   above_threshold_color=SLATE)
        for collection in tree.collections:
            collection.set_linewidth(.65)
        tree.axis("off")
    tri = np.tril(matrix("strong_both"), k=-1).astype(bool)
    i, j = np.where(tri)
    a.scatter(j, i, s=3, c=INK, lw=0, alpha=.83)
    low = (matrix("n_validation") < 10_000) & np.triu(np.ones_like(delta, dtype=bool), k=1)
    i, j = np.where(low)
    b.scatter(j, i, s=9, facecolors="none", edgecolors=INK, lw=.48, alpha=.72)
    for ax, im, bound, label in [(a, maps[0], 1, "秩相关系数（ρ）"),
                                  (b, maps[1], lim, "秩相关变化（Δρ）")]:
        cbax = ax.inset_axes([.155, -.149, .69, .037])
        cb = fig.colorbar(im, cax=cbax, orientation="horizontal", ticks=[-bound, 0, bound])
        cb.solids.set_rasterized(False)
        cb.outline.set_linewidth(.4)
        cbax.tick_params(length=2.6, labelsize=8.0, pad=2)
        cb.set_label(label, fontsize=8.7, labelpad=2)
    fig.legend(handles=[Line2D([], [], ls="", marker="s", color=TEAL, markersize=4, label="C 类字段"),
                        Line2D([], [], ls="", marker="s", color=PLUM, markersize=4, label="D 类字段"),
                        Line2D([], [], ls="", marker="s", color=RUST, markersize=4, label="金额"),
                        Line2D([], [], ls="", marker=".", color=INK, markersize=4, label="两段均强相关"),
                        Line2D([], [], ls="", marker="o", color=INK, markerfacecolor="none",
                               markeredgewidth=.48, markersize=3.2, label="后段样本量 < 10,000")],
               loc="lower center", bbox_to_anchor=(.52, .024), ncol=5, columnspacing=.95)
    return fig, [a, b]


FIGS = {
    "01_金额分布与分段欺诈率": fig1,
    "02_产品构成与卡种交叉": fig2,
    "03_相对时间趋势与构成分解": fig3,
    "04_身份覆盖与设备组比较": fig4,
    "05_金额ABC与复核覆盖": fig5,
    "06_匿名字段相关结构与时间变化": fig6,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-scripts", type=Path,
                        default=os.environ.get("NATURE_FIGURE_SCRIPTS"),
                        help="Optional directory containing the panel alignment audit")
    parser.add_argument("--figure", type=int, choices=range(1, 7), action="append")
    parser.add_argument("--device-source", type=Path, help="Regenerate daily device data from this Parquet")
    args = parser.parse_args()
    out = ROOT / "统计图件"
    vectors = out / "矢量版"
    qa = ROOT / "运行与核验"
    for path in [out, vectors, qa]:
        path.mkdir(exist_ok=True)
    if args.audit_scripts and args.audit_scripts.is_dir():
        sys.path.insert(0, str(args.audit_scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment
    else:
        require_matplotlib_panel_alignment = None
        if args.audit_scripts:
            print("Panel-audit helper unavailable; rendering with fixed GridSpec geometry.")
    for i, (name, render) in enumerate(FIGS.items(), 1):
        if args.figure and i not in args.figure:
            continue
        if i == 4 and (args.device_source or not (ROOT / "绘图源数据" / "04_device_day.csv").exists()):
            source = args.device_source or (ROOT.parent /
                "采集与预处理交接/预处理阶段/运行结果/data/analysis_train.parquet")
            export_device_daily(source)
        fig, panels = render()
        alignment = qa / f"{i:02}_alignment.json"
        if len(panels) == 1:
            alignment.write_text(json.dumps({"applicable": False, "reason": "Single main panel"}),
                                 encoding="utf-8")
        elif require_matplotlib_panel_alignment:
            require_matplotlib_panel_alignment(fig, axes=panels, panel_ids=list("abcdef"[:len(panels)]),
                                               json_out=alignment,
                                               require_panel_labels=True)
        fig.savefig(vectors / f"{name}.pdf")
        fig.savefig(vectors / f"{name}.svg")
        fig.savefig(out / f"{name}.png", dpi=450)
        print(f"Exported {name} (PNG 450 dpi, SVG, PDF)", flush=True)
        plt.close(fig)


if __name__ == "__main__":
    main()
