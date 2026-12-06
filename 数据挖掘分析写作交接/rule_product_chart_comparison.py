import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Rectangle

from calibration_rule_charts import (
    GRID, HERE, INK, MUTED, SIDE_IN, configure_fonts, holdout, panel_header, treemap_tiles,
)


TEAL = '#9ac7bb'
TEAL_INK = '#28635b'
SLATE = '#566e82'
PALE = '#eaf0f4'
SAND = '#e7c48b'
PRODUCT_COLORS = {'C': '#87b9ae', 'H': '#cfdae5', 'R': '#9cb4cf', 'S': '#e6bd7c'}


def evidence_tables(source):
    rules = holdout(source, 'rules_summary.csv').set_index('rule_id').sort_index()
    products = pd.read_csv(source / 'rules_products.csv')
    totals = products[['product', 'product_n', 'product_fraud']].drop_duplicates()
    active = products.loc[products.n.gt(0)].assign(expected=lambda table: table.n * table.product_fraud / table.product_n)
    pd.testing.assert_frame_equal(products.groupby('rule_id')[['n', 'fraud']].sum(), rules[['n', 'fraud']])
    np.testing.assert_allclose(active.lift, active.fraud / active.expected)
    return rules, active, totals.product_fraud.sum() / totals.product_n.sum()


def canvas():
    fig = plt.figure(figsize=(SIDE_IN, SIDE_IN), facecolor='white')
    grid = fig.add_gridspec(1000, 1000, left=0, right=1, bottom=0, top=1, wspace=0, hspace=0)
    return fig, fig.add_subplot(grid[285:715, 78:508]), fig.add_subplot(grid[285:715, 550:980])


def blank(ax):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()


def tile(ax, left, bottom, width, height, color, edge='none', linewidth=.55):
    ax.add_patch(Rectangle((left, bottom), width, height, facecolor=color, edgecolor=edge, lw=linewidth))


def confidence_mosaic(ax, rules, prevalence):
    ordered = rules.loc[['R02', 'R03', 'R06', 'R04', 'R01', 'R05', 'R07']]
    edges = np.r_[0, ordered.n.cumsum()]
    for record, left in zip(ordered.itertuples(), edges):
        tile(ax, left, 0, record.n, 1, PALE, 'white')
        tile(ax, left, 0, record.n, record.precision, TEAL, 'white')
    ax.axhline(prevalence, color=SLATE, ls=(0, (3, 2)), lw=.8, zorder=4)
    ax.errorbar((edges[:-1] + edges[1:]) / 2, ordered.precision,
                yerr=[ordered.precision - ordered.precision_lo, ordered.precision_hi - ordered.precision],
                color=TEAL_INK, lw=.8, capsize=2, fmt='none', zorder=5)
    ax.set(xlim=(0, edges[-1]), ylim=(0, 1), ylabel='规则置信度')
    ax.set_yticks([0, .25, .5, .75, 1], labels=['0', '25%', '50%', '75%', '100%'])
    ax.set_xticks([])
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    for record, left in zip(ordered.itertuples(), edges):
        staggered = record.Index in {'R04', 'R05'}
        ax.annotate(record.Index, (left + record.n / 2, 0), xytext=(0, -16 if staggered else -5),
                    textcoords='offset points', ha='center', va='top', fontsize=7.1, color=MUTED,
                    arrowprops=dict(arrowstyle='-', color='#a3b1b9', lw=.55, shrinkA=2, shrinkB=2) if staggered else None,
                    annotation_clip=False)
    ax.text(.5, -.145, '矩形宽度 ∝ 命中笔数', transform=ax.transAxes, ha='center', va='top', fontsize=8, color=MUTED)


def product_treemap(ax, products):
    blank(ax)
    palette = (SAND, '#d1dfe9', '#b7d6cd', '#82b7a9')
    groups = {'C': (.005, .515, .990, .435), 'H': (.005, .300, .471, .157), 'R': (.524, .300, .471, .157),
              'S': (.005, .086, .471, .157), 'W': (.524, .086, .471, .157)}
    for product, bounds in groups.items():
        rows = products.loc[products['product'].eq(product)].sort_values('n', ascending=False)
        left, bottom, _, height = bounds
        ax.text(left, bottom + height + .011, f'{product}  ·  {rows.n.sum():,}', va='bottom', fontsize=7.8, color=MUTED)
        for record, (tile_x, tile_y, width, height) in treemap_tiles(list(rows.itertuples()), bounds):
            shade = palette[np.searchsorted([1, 2, 4], record.lift, side='right')]
            tile(ax, tile_x, tile_y, width, height, shade, 'white', .65)
            if width < .089 or height < .057:
                continue
            if width >= .24 and height >= .095:
                label = f'{record.rule_id}  {record.lift:.2f}×'
            elif width >= .115 and height >= .125:
                label = f'{record.rule_id}\n{record.lift:.2f}×'
            else:
                label = record.rule_id
            ax.text(tile_x + width / 2, tile_y + height / 2, label, ha='center', va='center',
                    fontsize=7, fontweight='bold' if record.rule_id == 'R07' else 'normal', linespacing=1.1)
    for left, color, label in zip((.005, .227, .484, .743), palette, ('<1×', '1–<2×', '2–<4×', '≥4×')):
        tile(ax, left, .012, .041, .025, color)
        ax.text(left + .053, .024, label, va='center', fontsize=7, color=MUTED)


def circle_counts(ax, rules):
    blank(ax)
    for index, record in enumerate(rules.itertuples()):
        row, column = divmod(index, 3)
        center = (.166 + .334 * column, .825 - .329 * row)
        outer = .118 * np.sqrt(record.n / rules.n.max())
        inner = outer * np.sqrt(record.precision)
        ax.add_patch(Circle(center, outer, fc=PALE, ec='#c2cfd9', lw=.6))
        ax.add_patch(Circle(center, inner, fc=TEAL, ec='none'))
        ax.text(center[0], center[1] + .135, record.Index, ha='center', va='bottom', fontsize=8.3)
        ax.text(center[0], center[1] - .129, f'{record.n:,} · {record.precision:.1%}', ha='center', va='top',
                fontsize=7.3, color=MUTED)
    for bottom, face, edge, label in [(.123, PALE, '#c2cfd9', '命中交易'), (.064, TEAL, 'none', '其中为欺诈')]:
        ax.add_patch(Circle((.577, bottom), .014, fc=face, ec=edge, lw=.65))
        ax.text(.607, bottom, label, va='center', fontsize=7.4, color=MUTED)


def paired_squares(ax, center_x, center_y, actual, expected):
    scale = .088 / np.sqrt(max(actual, expected))
    observed_side = np.sqrt(actual) * scale
    expected_side = np.sqrt(expected) * scale
    tile(ax, center_x - observed_side / 2, center_y - observed_side / 2, observed_side, observed_side,
         TEAL if actual >= expected else SAND)
    tile(ax, center_x - expected_side / 2, center_y - expected_side / 2, expected_side, expected_side,
         'none', SLATE, .72)


def expected_glyphs(ax, products):
    blank(ax)
    groups = {'C': (.010, .955), 'R': (.010, .676), 'H': (.586, .676), 'S': (.010, .397), 'W': (.735, .397)}
    for product, (left, top) in groups.items():
        rows = products.loc[products['product'].eq(product)].sort_values('rule_id')
        ax.text(left, top, product, ha='left', va='bottom', fontsize=8.1, fontweight='bold')
        ax.hlines(top - .020, left, left + .139 * len(rows) - .015, color=GRID, lw=.55)
        for index, record in enumerate(rows.itertuples()):
            center_x = left + .061 + .139 * index
            paired_squares(ax, center_x, top - .121, record.fraud, record.expected)
            ax.text(center_x, top - .190, record.rule_id, ha='center', va='center', fontsize=7, color=MUTED)
            ax.text(center_x, top - .237, f'{record.lift:.2f}×', ha='center', va='center', fontsize=7.25,
                    fontweight='bold' if record.rule_id == 'R07' else 'normal')
    tile(ax, .010, .042, .035, .035, 'none', SLATE, .72)
    ax.text(.058, .0595, '按产品基准率预期', va='center', fontsize=7.4, color=MUTED)
    tile(ax, .505, .042, .035, .035, TEAL)
    ax.text(.553, .0595, '实际欺诈', va='center', fontsize=7.4, color=MUTED)


def unit_square(ax, left, bottom, side, fractions, colors):
    breaks = np.r_[0, 100 * np.cumsum(fractions)]
    breaks[-1] = 100
    unit = side / 10
    for cell in range(100):
        row, column = divmod(cell, 10)
        xpos = left + column * unit
        ypos = bottom + row * unit
        for start, end, color in zip(breaks[:-1], breaks[1:], colors):
            low, high = max(start, cell), min(end, cell + 1)
            if high > low:
                tile(ax, xpos + (low - cell) * unit, ypos, (high - low) * unit, unit, color)
    for step in range(11):
        ax.hlines(bottom + step * unit, left, left + side, color='white', lw=.50)
        ax.vlines(left + step * unit, bottom, bottom + side, color='white', lw=.50)


def rule_unit_squares(ax, rules):
    blank(ax)
    for index, record in enumerate(rules.itertuples()):
        row, column = divmod(index, 3)
        left, bottom = .048 + .333 * column, .716 - .328 * row
        unit_square(ax, left, bottom, .238, (record.precision, 1 - record.precision), (TEAL, PALE))
        ax.text(left + .119, bottom + .250, record.Index, ha='center', va='bottom', fontsize=8.2)
        ax.text(left + .119, bottom - .014, f'{record.precision:.1%} · {record.n:,} 笔', ha='center', va='top',
                fontsize=7.2, color=MUTED)
    tile(ax, .480, .147, .030, .030, TEAL)
    ax.text(.532, .162, '欺诈占比 · 每格 1 个百分点', va='center', fontsize=7.3, color=MUTED)


def rule07_composition(ax, products):
    blank(ax)
    rows = products.loc[products.rule_id.eq('R07')].set_index('product').loc[list(PRODUCT_COLORS)]
    ax.text(.006, .968, 'R07', va='center', fontsize=8.5, fontweight='bold')
    for left, name, values in [(.034, '命中交易', rows.n), (.544, '命中欺诈', rows.fraud)]:
        unit_square(ax, left, .455, .410, values / values.sum(), list(PRODUCT_COLORS.values()))
        ax.text(left + .205, .887, name, ha='center', va='bottom', fontsize=8.1)
        ax.text(left + .205, .430, f'{values.sum():,} 笔', ha='center', va='top', fontsize=7.6, color=MUTED)
    columns = (.224, .549, .882)
    for xpos, title in zip(columns, ('命中笔数', '欺诈笔数', '产品内提升度')):
        ax.text(xpos, .325, title, ha='center', va='center', fontsize=7.5, color=MUTED)
    ax.hlines(.285, .014, .996, color=GRID, lw=.7)
    for index, (product, row) in enumerate(rows.iterrows()):
        ypos = .239 - index * .062
        tile(ax, .016, ypos - .014, .030, .030, PRODUCT_COLORS[product])
        ax.text(.058, ypos, product, va='center', fontsize=7.7)
        for xpos, value in zip(columns, (f'{row.n:,}', f'{row.fraud:,}', f'{row.lift:.2f}×')):
            ax.text(xpos, ypos, value, ha='center', va='center', fontsize=7.7,
                    fontweight='bold' if xpos == columns[-1] and product in ('C', 'S') else 'normal')


def main():
    parser = argparse.ArgumentParser(description='Plot three ways to compare rule and product results.')
    parser.add_argument('--source', type=Path, default=HERE / 'evidence')
    parser.add_argument('--out', type=Path, default=HERE / '图3三版候选')
    parser.add_argument('--audit-dir', type=Path)
    parser.add_argument('--audit-tools', type=Path)
    args = parser.parse_args()
    if bool(args.audit_dir) != bool(args.audit_tools):
        parser.error('--audit-dir and --audit-tools must be provided together')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.audit_dir:
        args.audit_dir.mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(args.audit_tools))
        from audit_panel_alignment import require_matplotlib_panel_alignment
    rules, products, prevalence = evidence_tables(args.source)
    configure_fonts()
    for name, draw_left, draw_right in (
        ('03A_area', lambda ax: confidence_mosaic(ax, rules, prevalence), lambda ax: product_treemap(ax, products)),
        ('03B_reference', lambda ax: circle_counts(ax, rules), lambda ax: expected_glyphs(ax, products)),
        ('03C_composition', lambda ax: rule_unit_squares(ax, rules), lambda ax: rule07_composition(ax, products)),
    ):
        fig, left, right = canvas()
        try:
            draw_left(left)
            draw_right(right)
            panel_header(left, 'a', gap=10)
            panel_header(right, 'b', gap=10)
            if args.audit_dir:
                require_matplotlib_panel_alignment(fig, json_out=args.audit_dir / f'{name}.alignment.json',
                                                   require_panel_labels=True, strict=True)
            for extension in ('png', 'pdf', 'svg'):
                fig.savefig(args.out / f'{name}.{extension}', dpi=600)
        finally:
            plt.close(fig)


if __name__ == '__main__':
    main()
