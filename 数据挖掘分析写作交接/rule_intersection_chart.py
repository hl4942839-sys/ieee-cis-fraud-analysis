from pathlib import Path
from shutil import copyfile

from chart_layouts import AX, BL, BLUE, FAINT, HAIR, INK, LILAC, LL, MINT, ML, PEACH, PL
from chart_layouts import key, legend, percent, read, save
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon, Rectangle
import numpy as np


INTERSECTION_SOURCE = Path(__file__).resolve().parent / 'figures_final' / 'source_data'
PANEL_LEFT, PANEL_RIGHT = .123, .952
DEPTH_SLANT = .46


def page():
    return plt.figure(figsize=(160 / 25.4, 160 / 25.4), dpi=144)


def grid(plot, direction='both'):
    plot.set_axisbelow(True)
    plot.grid(axis=direction, color=HAIR, lw=.58)


def calibration(source, output):
    bins = read(source, 'calibration_bins').query('window == "holdout"').set_index(['calibration', 'bin'])
    raw = bins.loc['raw'].sort_index()
    platt = bins.loc['platt'].reindex(raw.index)
    np.testing.assert_array_equal(raw[['n', 'fraud']], platt[['n', 'fraud']])
    observed = raw.fraud / raw.n
    np.testing.assert_allclose(observed, raw.observed_rate)
    np.testing.assert_allclose(observed, platt.observed_rate)

    fig = page()
    layout = fig.add_gridspec(2, 1, left=PANEL_LEFT, right=PANEL_RIGHT, bottom=.093, top=.912,
                              height_ratios=[1.32, 1], hspace=.37)
    reliability = fig.add_subplot(layout[0])
    coverage = fig.add_subplot(layout[1])

    lower, upper = .000075, 1.22
    ticks = [.0001, .001, .01, .10, 1]
    reliability.set(xscale='log', yscale='log', xlim=(lower, upper), ylim=(lower, upper),
                    xlabel='分箱平均预测概率（对数）', ylabel='观察欺诈率（对数）')
    for coord in [reliability.xaxis, reliability.yaxis]:
        coord.set_ticks(ticks, ['0.01%', '0.1%', '1%', '10%', '100%'])
    reliability.minorticks_off()
    grid(reliability)
    reliability.plot([lower, upper], [lower, upper], color=AX, lw=.88, ls=(0, (4, 3)), zorder=2)
    reliability.hlines(observed, raw.mean_pred, platt.mean_pred, color=AX, lw=1.12, zorder=3)
    reliability.scatter(raw.mean_pred, observed, fc=PEACH, ec=PL, marker='s', s=29, lw=.78, zorder=4)
    reliability.scatter(platt.mean_pred, observed, fc=MINT, ec=ML, marker='o', s=31, lw=.86, zorder=5)
    ideal = key('理想校准', AX)
    ideal.set_linestyle((0, (4, 3)))
    legend(fig, [key('校准前', PL, 's', PEACH, False), key('Platt 校准后', ML, 'o', MINT, False), ideal],
           .53, .953)

    high_to_low = raw.sort_index(ascending=False)
    running = (high_to_low[['n', 'fraud']].cumsum() / high_to_low[['n', 'fraud']].sum()).to_numpy()
    trade, fraud = np.vstack([[0, 0], running]).T
    positions = np.arange(len(trade))
    coverage.set(xlim=(0, positions[-1] + .18), ylim=(0, 1.065),
                 xlabel='依次纳入风险分箱（从高到低）', ylabel='累计占比')
    coverage.set_xticks(positions[1:], high_to_low.index)
    percent(coverage.yaxis, [0, .25, .50, .75, 1])
    grid(coverage)
    coverage.fill_between(positions, trade, fraud, fc=LILAC, alpha=.4, lw=0, zorder=2)
    coverage.plot(positions, trade, color=BL, marker='s', mfc=BLUE, mew=.75, ms=3.5, lw=1.12,
                  markevery=slice(1, None), zorder=3)
    coverage.plot(positions, fraud, color=LL, marker='o', mfc=LILAC, mew=.75, ms=4, lw=1.25,
                  markevery=slice(1, None), zorder=4)
    legend(fig, [key('全部交易', BL, 's', BLUE), key('欺诈交易', LL, 'o', LILAC)], .84, .422)
    save(fig, output, '02_calibration_shift')


def rule_performance(plot, rules):
    plot.set(xscale='log', xlim=(355, 5400), ylim=(0, .94), xlabel='命中笔数（对数）', ylabel='规则置信度')
    plot.set_xticks([400, 800, 1600, 3200], ['400', '800', '1,600', '3,200'])
    percent(plot.yaxis, [0, .20, .40, .60, .80])
    plot.minorticks_off()
    grid(plot)
    offsets = {'R01': (7, 0), 'R02': (0, 19), 'R03': (-1, 22), 'R04': (10, -7),
               'R05': (7, -13), 'R06': (8, 2), 'R07': (-7, -5)}
    for rule in rules.itertuples():
        face, edge, marker = (BLUE, BL, 'o') if rule.visible else (LILAC, LL, 'D')
        plot.errorbar(rule.n, rule.precision, yerr=[[rule.precision - rule.precision_lo],
                                                   [rule.precision_hi - rule.precision]],
                      color=edge, fmt=marker, mfc=face, ms=5.3, mew=.86, capsize=2.3, elinewidth=.9, zorder=3)
        xoff, yoff = offsets[rule.Index]
        align = 'right' if xoff < 0 else 'left' if xoff > 0 else 'center'
        plot.annotate(rule.Index, (rule.n, rule.precision), (xoff, yoff), textcoords='offset points',
                      ha=align, va='center', color=INK, fontsize=8.1, zorder=4)


def product_tiles(plot, products, rule_ids, product_ids):
    plot.set(xlim=(-.5, len(rule_ids) - .5), ylim=(len(product_ids) - .5, -.5), ylabel='产品')
    plot.set_xticks(np.arange(len(rule_ids)), rule_ids)
    plot.xaxis.tick_top()
    plot.set_yticks(np.arange(len(product_ids)), product_ids)
    plot.tick_params(axis='both', length=0, pad=5)
    plot.spines[['bottom', 'left']].set_visible(False)
    product_positions = {name: index for index, name in enumerate(product_ids)}
    rule_positions = {name: index for index, name in enumerate(rule_ids)}
    for segment in products.itertuples(index=False):
        xpos, ypos = rule_positions[segment.rule_id], product_positions[segment.product]
        face = FAINT
        if segment.n >= 20:
            strength = .25 + .75 * min(abs(np.log(segment.lift)) / np.log(12), 1) if segment.lift else 1
            tone = LILAC if segment.lift >= 1 else PEACH
            face = 1 - strength * (1 - np.array(to_rgb(tone)))
        plot.add_patch(Rectangle((xpos - .474, ypos - .455), .948, .91, fc=face, lw=0))
        if segment.n >= 20:
            plot.text(xpos, ypos - .145, f'{segment.lift:.2f}×', ha='center', va='center', fontsize=8.5)
            plot.text(xpos, ypos + .202, f'{segment.n:,}', ha='center', va='center', fontsize=7, color='#4E6878')
        elif segment.n > 0:
            plot.text(xpos, ypos, f'{segment.n} 笔', ha='center', va='center', fontsize=7, color='#4E6878')


def rule_matrix(source, output):
    rules = read(source, 'rules_summary').query('window == "holdout"').set_index('rule_id').sort_index()
    products = read(source, 'rules_products')
    strata = products.drop_duplicates('product').set_index('product').sort_index()
    baseline = strata.product_fraud / strata.product_n
    totals = products.groupby('rule_id')[['n', 'fraud']].sum().reindex(rules.index)
    np.testing.assert_array_equal(totals, rules[['n', 'fraud']])
    eligible = products.loc[products.n >= 20]
    np.testing.assert_allclose(eligible.lift, eligible.fraud / eligible.n / baseline.reindex(eligible['product']).to_numpy())

    fig = page()
    layout = fig.add_gridspec(2, 1, left=PANEL_LEFT, right=PANEL_RIGHT, bottom=.070, top=.920,
                              height_ratios=[1, .96], hspace=.40)
    performance = fig.add_subplot(layout[0])
    tiles = fig.add_subplot(layout[1])
    rule_performance(performance, rules)
    legend(fig, [key('业务可见规则', BL, 'o', BLUE, False), key('匿名字段规则', LL, 'D', LILAC, False)], .53, .953)
    product_tiles(tiles, products, rules.index, strata.index)
    fig.text(PANEL_RIGHT, .475, '产品内提升度 / 命中笔数', ha='right', va='center', fontsize=8.1)
    save(fig, output, '03_rule_matrix')


def project(count, band, height):
    return count - DEPTH_SLANT * band, .11 * count + .96 * band + .74 * height


def prism(plot, count, band, height, face, edge):
    left, right = count - .137, count + .137
    near, far = band - .22, band + .22
    tone = np.array(to_rgb(face))
    faces = [
        ([(left, near, 0), (left, far, 0), (left, far, height), (left, near, height)], .88 * tone),
        ([(left, near, 0), (right, near, 0), (right, near, height), (left, near, height)], tone),
        ([(left, near, height), (right, near, height), (right, far, height), (left, far, height)], .68 * tone + .32),
    ]
    for vertices, color in faces:
        plot.add_patch(Polygon([project(*point) for point in vertices], fc=color, ec=edge, lw=.47))


def intersection_columns(plot, records, rule_count):
    end_count, end_band = rule_count + .5, 3.5
    bands = 3 - np.searchsorted([.10, .30, .60], records.rate, side='right')
    buckets = records.groupby([records.match_count, bands]).n.sum()
    np.testing.assert_equal(buckets.sum(), records.n.sum())
    palette = [(LILAC, LL), (PEACH, PL), (MINT, ML), (BLUE, BL)]
    plot.set(xlim=(-1.32, end_count + .24), ylim=(-.88, 6.61), xticks=[], yticks=[])
    plot.set_axis_off()

    def stroke(start, end, color=HAIR, width=.56):
        plot.plot(*zip(project(*start), project(*end)), color=color, lw=width, zorder=1)

    floor = [(.5, -.5, 0), (end_count, -.5, 0), (end_count, end_band, 0), (.5, end_band, 0)]
    plot.add_patch(Polygon([project(*point) for point in floor], fc='none', ec=HAIR, lw=.60, zorder=0))
    for count in np.arange(1.5, end_count, 1):
        stroke((count, -.5, 0), (count, end_band, 0))
    for band in [.5, 1.5, 2.5]:
        stroke((.5, band, 0), (end_count, band, 0))
    for count in [10, 100, 1000]:
        height = np.log10(1 + count)
        stroke((.5, end_band, height), (end_count, end_band, height))
        xpos, ypos = project(.5, end_band, height)
        plot.plot([xpos - .09, xpos], [ypos, ypos], color=AX, lw=.62)
        plot.text(xpos - .16, ypos, f'{count:,}', ha='right', va='center', fontsize=8.5)
    for start, stop in [(floor[0], floor[1]), (floor[0], floor[3]), (floor[3], (.5, end_band, 3.65))]:
        stroke(start, stop, AX, .74)

    ordered = sorted(buckets.items(), key=lambda item: item[0][1] + DEPTH_SLANT * item[0][0], reverse=True)
    for (count, band), transactions in ordered:
        prism(plot, count, band, np.log10(1 + transactions), *palette[band])

    for count in range(1, rule_count + 1):
        xpos, ypos = project(count, -.5, 0)
        plot.text(xpos, ypos - .235, str(count), ha='center', va='center', fontsize=8.5)
    for band, (name, (_, edge)) in enumerate(zip(['60–100%', '30–60%', '10–30%', '<10%'], palette)):
        stroke((.32, band, 0), (.5, band, 0), edge, .65)
        xpos, ypos = project(.5, band, 0)
        plot.text(xpos - .245, ypos - .02, name, ha='right', va='center', color=edge, fontsize=8.5)
    plot.text(-.18, -.61, '交集欺诈率', ha='right', va='center', fontsize=9)
    plot.text(4.34, -.61, '命中规则数', ha='center', va='center', fontsize=9)
    plot.text(-1.20, 6.50, '交易笔数（对数）', ha='center', va='center', fontsize=9)


def exact_intersections(plot, records, rule_ids):
    header = 1
    top, bottom = -.5 - header, len(records) - .5
    membership_end, metric_end = .550, .770
    plot.set(xlim=(0, 1), ylim=(bottom, top), xticks=[], yticks=[])
    plot.set_axis_off()
    columns = np.linspace(.044, membership_end - .041, len(rule_ids))
    plot.add_patch(Rectangle((0, top), 1, header, fc='#EAF3F7', lw=0))
    for xpos, label in zip(columns, rule_ids):
        plot.text(xpos, -.5 - header / 2, label, ha='center', va='center',
                  fontsize=7.7)
    for row, member in enumerate(records[rule_ids].to_numpy(dtype=bool)):
        if row % 2 == 0:
            plot.axhspan(row - .5, row + .5, fc=FAINT, lw=0, zorder=0)
        hits = columns[member]
        plot.scatter(columns, np.full(len(columns), row), s=8, fc=HAIR, lw=0, zorder=1)
        plot.hlines(row, hits[0], hits[-1], color=ML, lw=.99, zorder=2)
        plot.scatter(hits, np.full(len(hits), row), s=20, fc=MINT, ec=ML, lw=.72, zorder=3)
    plot.vlines([membership_end, metric_end], -.5, bottom, colors=HAIR, lw=.46)
    plot.add_patch(Rectangle((0, top), 1, bottom - top, fc='none', ec=HAIR, lw=.68, clip_on=False, zorder=6))

    plot.text(.674, -1, '笔数（对数）', ha='center', va='center', fontsize=7.55)
    plot.text(.885, -1, '欺诈率', ha='center', va='center', fontsize=8)
    extent = np.log1p(records.n) / np.log1p(records.n.max())
    for row, (record, fraction) in enumerate(zip(records.itertuples(), extent)):
        for left, width, value, face, track in [(.563, .076, fraction, BLUE, '#E5EEF3'),
                                                (.786, .072, record.rate, LILAC, '#ECE8F1')]:
            plot.barh(row, width, left=left, height=.38, color=track, lw=0, zorder=1)
            plot.barh(row, width * value, left=left, height=.38, color=face, lw=0, zorder=2)
        plot.text(.752, row, f'{record.n:,}', ha='right', va='center', fontsize=8.15)
        plot.text(.979, row, f'{record.rate:.1%}', ha='right', va='center', fontsize=8.15)


def intersections(source, output):
    whole = read(INTERSECTION_SOURCE, 'rule_intersections')
    totals = read(source, 'rules_summary').query('window == "holdout"').set_index('rule_id').sort_index()
    rule_ids = totals.index.to_list()
    union = read(source, 'rules_union').set_index('segment').loc[['none', 'exactly_one', 'at_least_two']]
    membership = whole[rule_ids].to_numpy()
    np.testing.assert_array_equal(membership @ (1 << np.arange(len(rule_ids))), whole['mask'])
    np.testing.assert_array_equal(membership.sum(axis=1), whole.match_count)
    np.testing.assert_array_equal(whole[['n', 'fraud']].to_numpy().T @ membership, totals[['n', 'fraud']].to_numpy().T)
    grouped = whole.groupby(whole.match_count.clip(upper=2))[['n', 'fraud']].sum().reindex([0, 1, 2])
    np.testing.assert_array_equal(grouped.to_numpy(), union[['n', 'fraud']].to_numpy())
    np.testing.assert_allclose(union.precision, union.fraud / union.n)
    records = whole.loc[whole['mask'] > 0].copy()
    np.testing.assert_array_less(0, records.n)
    records['rate'] = records.fraud / records.n
    selected = records.loc[records.n >= 50].sort_values(['n', 'rate', 'mask'], ascending=[False, False, True])

    fig = page()
    layout = fig.add_gridspec(2, 1, left=.288, right=.744, bottom=.036, top=.982, hspace=.034 / .456)
    spatial = fig.add_subplot(layout[0])
    exact = fig.add_subplot(layout[1])
    spatial.set_box_aspect(1)
    exact.set_box_aspect(1)
    intersection_columns(spatial, records, len(rule_ids))
    exact_intersections(exact, selected, rule_ids)
    save(fig, output, '04_intersection_atlas')

    original = INTERSECTION_SOURCE / 'rule_intersections.csv'
    destination = output / 'source_data' / original.name
    if destination.resolve() != original.resolve():
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(original, destination)
