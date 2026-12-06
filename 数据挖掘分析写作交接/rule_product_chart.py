from chart_layouts import read, save, style

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, PercentFormatter
import numpy as np


STEM = '03_rule_product_profile'
PANEL_MM = 92
PLOT_MM = 66
LEFT_MM = 20
BOTTOM_MM = 14
SPARSE_THRESHOLD = 20
WEEKLY_THRESHOLD = 5
INK = '#222426'
GUIDE = '#C3C8C9'
BACKGROUND = '#70B9AC'
WEEKLY_COLOR = '#8ACBBC'
RULE_MARKERS = {
    'R01': ('o', '#9DB6D6', '#5A7496'),
    'R02': ('s', '#EFC5A4', '#AD7955'),
    'R03': ('^', '#A9C9A4', '#5C8557'),
    'R04': ('D', '#C0AECE', '#80718F'),
    'R05': ('v', '#E6CE8A', '#9A8548'),
    'R06': ('P', '#C2C5C5', '#727778'),
    'R07': ('*', '#D8A9BE', '#98667E'),
}
PRODUCT_MARKERS = {
    'C': ('o', '#83ACE2', '#41679F'),
    'S': ('^', '#E89D96', '#A15B53'),
}
RULE_LABEL_OFFSETS = {
    'R01': (6.5, -10),
    'R02': (6.5, 11),
    'R03': (7, 5),
    'R04': (7, 5),
    'R05': (7, -5),
    'R07': (-6.5, 0),
}


def load_evidence(source):
    rules = read(source, 'rules_summary').query('window == "holdout"').set_index('rule_id').sort_index()
    products = read(source, 'rules_products').set_index(['rule_id', 'product']).sort_index()
    holdout = read(source, 'time_windows').set_index('window').loc['holdout']

    if not rules.index.is_unique or not products.index.is_unique:
        raise ValueError('The evidence contains duplicate rules or rule-by-product rows.')
    if set(rules.index) != RULE_MARKERS.keys():
        raise ValueError('The holdout rules do not match the seven figure markers.')
    totals = products.groupby(level='rule_id')[['n', 'fraud']].sum()
    if not totals.equals(rules[['n', 'fraud']]):
        raise ValueError('Product counts do not reconcile with the holdout rules.')
    if len(products) != len(rules) * len(products.index.levels[1]):
        raise ValueError('The rule-by-product table is incomplete.')

    rules = rules.assign(hit_share=rules['n'] / holdout['n'], fraud_share=rules['fraud'] / holdout['fraud'])
    products = products.assign(hit_share=products['n'] / products['product_n'],
                               fraud_share=products['fraud'] / products['product_fraud'])
    for frame in (rules, products):
        np.testing.assert_allclose(frame['hit_share'], frame['support'])
        np.testing.assert_allclose(frame['fraud_share'], frame['recall'])

    weekly = None
    if (source / 'rules_product_weeks.csv').is_file():
        weekly = read(source, 'rules_product_weeks')
        totals_by_product = weekly.groupby(['rule_id', 'product'])[['n', 'fraud']].sum()
        if not totals_by_product.equals(products[['n', 'fraud']]):
            raise ValueError('Weekly counts do not reconcile with the holdout product counts.')
        weekly = weekly.assign(hit_share=weekly['n'] / weekly['product_n'],
                               fraud_share=weekly['fraud'] / weekly['product_fraud'])
    return rules, products, weekly


def panel_axes(figure, offset_mm, panel):
    width_mm = figure.get_figwidth() * 25.4
    plot = figure.add_axes(((offset_mm + LEFT_MM) / width_mm, BOTTOM_MM / PANEL_MM,
                           PLOT_MM / width_mm, PLOT_MM / PANEL_MM), label=panel)
    plot.spines[:].set_visible(True)
    for spine in plot.spines.values():
        spine.set(color=INK, linewidth=.8)
    plot.set_xlabel('命中交易占比', color=INK, fontsize=9.7, labelpad=6)
    plot.set_ylabel('捕获欺诈占比', color=INK, fontsize=9.7, labelpad=6)
    plot.tick_params(which='major', direction='out', length=3, width=.75, pad=3, labelcolor=INK, color=INK)
    plot.tick_params(which='minor', direction='out', length=1.6, width=.45, color=INK)
    plot.text(-15 / PLOT_MM, 1 + 4 / PLOT_MM, panel, transform=plot.transAxes,
              fontsize=15, color=INK, va='bottom')
    return plot


def draw_marker(plot, anchor, marker_style):
    marker, face, edge = marker_style
    plot.scatter(*anchor, marker=marker, s=45, facecolor=face, edgecolor=edge, linewidth=.85, zorder=3)


def annotate_share(plot, anchor, position, *, align, arrow_start):
    label = f'({anchor[0]:.2%}, {anchor[1]:.2%})'
    plot.annotate(label, anchor, xytext=position, ha=align, va='center', fontsize=7.8, color=INK,
                  arrowprops=dict(arrowstyle='-|>', connectionstyle='arc3,rad=0', color=INK,
                                  lw=.65, shrinkA=2, shrinkB=3.5, relpos=arrow_start, mutation_scale=7), zorder=4)


def overall_panel(plot, rules):
    plot.set(xlim=(0, .05), ylim=(0, .25), xticks=np.linspace(0, .05, 6), yticks=np.linspace(0, .25, 6))
    plot.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    plot.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    for lift in (1, 5, 20):
        end = min(.05, .25 / lift)
        plot.plot([0, end], [0, end * lift], color=GUIDE, lw=.7, zorder=1)

    for rule, row in rules.iterrows():
        anchor = (row.hit_share, row.fraud_share)
        draw_marker(plot, anchor, RULE_MARKERS[rule])
        offset = RULE_LABEL_OFFSETS.get(rule, (6.5, 0))
        plot.annotate(rule, anchor, xytext=offset, textcoords='offset points',
                      fontsize=8, color=INK, ha='right' if offset[0] < 0 else 'left', va='center', zorder=4)

    annotate_share(plot, tuple(rules.loc['R02', ['hit_share', 'fraud_share']]), (.037, .236),
                   align='right', arrow_start=(.86, 0))
    r03 = tuple(rules.loc['R03', ['hit_share', 'fraud_share']])
    annotate_share(plot, r03, (.0145, .054), align='left', arrow_start=(0, .72))


def product_panel(plot, products, weekly):
    plot.set(xscale='log', yscale='log', xlim=(.0005, 1), ylim=(.002, 1))
    plot.set_xticks([.001, .01, .1, 1], ['0.1%', '1%', '10%', '100%'])
    plot.set_yticks([.002, .01, .1, 1], ['0.2%', '1%', '10%', '100%'])
    for axis in (plot.xaxis, plot.yaxis):
        axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        axis.set_minor_formatter(NullFormatter())
    plot.plot([.002, 1], [.002, 1], color=GUIDE, lw=.8, zorder=1)

    highlighted = [('R07', product) for product in PRODUCT_MARKERS]
    visible = products.loc[(products['n'] >= SPARSE_THRESHOLD) & (products['fraud'] > 0)]
    if weekly is not None:
        weekly_points = weekly.set_index(['rule_id', 'product']).loc[visible.index]
        weekly_points = weekly_points.query('n >= @WEEKLY_THRESHOLD and fraud > 0')
        plot.scatter(weekly_points['hit_share'], weekly_points['fraud_share'], s=12,
                     facecolor=WEEKLY_COLOR, edgecolor='none', alpha=.84, zorder=2)
    background = visible.drop(index=highlighted)
    plot.scatter(background['hit_share'], background['fraud_share'], s=25, facecolor=BACKGROUND,
                 edgecolor='#408C80', linewidth=.6, zorder=3)

    for product, anchor_offset, position, arrow_start in (
        ('C', (-2, 14), (.080, .72), (.95, .03)),
        ('S', (-5.5, 4), (.91, .039), (.79, .94)),
    ):
        anchor = tuple(visible.loc[('R07', product), ['hit_share', 'fraud_share']])
        draw_marker(plot, anchor, PRODUCT_MARKERS[product])
        plot.annotate(f'R07-{product}', anchor, xytext=anchor_offset, textcoords='offset points',
                      fontsize=8, color=INK, ha='left' if product == 'C' else 'center', va='bottom', zorder=4)
        annotate_share(plot, anchor, position, align='right', arrow_start=arrow_start)


def make_rule_figure(rules, products, weekly=None, panel=None):
    width_mm = 2 * PANEL_MM if panel is None else PANEL_MM
    figure = plt.figure(figsize=(width_mm / 25.4, PANEL_MM / 25.4), dpi=144)
    if panel is None or panel == 'a':
        overall_panel(panel_axes(figure, 0, 'a'), rules)
    if panel is None or panel == 'b':
        offset_mm = PANEL_MM if panel is None else 0
        product_panel(panel_axes(figure, offset_mm, 'b'), products, weekly)
    return figure


def plot_rule_products(source, output):
    evidence = load_evidence(source)
    with plt.rc_context():
        style()
        save(make_rule_figure(*evidence), output, STEM)
