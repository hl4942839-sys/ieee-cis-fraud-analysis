import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, PercentFormatter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, AX, HAIR = '#203947', '#6E8A9D', '#D9E8EF'
BLUE, BL = '#B1D5E9', '#3E769A'
MINT, ML = '#ABDCCD', '#367D71'
PEACH, PL = '#F1C6B9', '#A65E53'
LILAC, LL = '#DBCFED', '#7B65A1'
FAINT = '#F3F8FB'
WARM = '#FAF0E4'
WIDTH_MM, HEIGHT_MM = 160, 88
FONT_FAMILY = 'DengXian'


def read(source, name):
    return pd.read_csv(source / f'{name}.csv')


def save(fig, output, stem):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    limits = fig.bbox.padded(-1)
    artists = [*fig.axes, *fig.texts, *fig.legends, *[axis.legend_ for axis in fig.axes if axis.legend_]]
    for artist in artists:
        extent = artist.get_tightbbox(renderer)
        if extent is not None and (extent.x0 < limits.x0 or extent.y0 < limits.y0 or
                                   extent.x1 > limits.x1 or extent.y1 > limits.y1):
            raise ValueError(f'{stem}: artist outside canvas: {extent.bounds}')
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(output / f'{stem}.{extension}', dpi=450)
    plt.close(fig)


def style():
    font_manager.findfont(font_manager.FontProperties(family=[FONT_FAMILY], weight='normal'), fallback_to_default=False)
    plt.rcParams.update({'font.family': [FONT_FAMILY], 'font.weight': 'normal', 'font.style': 'normal', 'font.size': 8.8,
                         'axes.labelsize': 9.4, 'axes.labelweight': 'normal', 'axes.titleweight': 'normal',
                         'text.color': INK, 'axes.labelcolor': INK, 'axes.titlecolor': INK, 'xtick.labelcolor': INK,
                         'ytick.labelcolor': INK, 'axes.edgecolor': AX, 'axes.linewidth': .65,
                         'axes.spines.top': False, 'axes.spines.right': False, 'xtick.color': AX,
                         'ytick.color': AX, 'xtick.major.size': 2.4, 'ytick.major.size': 2.4,
                         'xtick.major.width': .55, 'ytick.major.width': .55, 'legend.labelcolor': INK,
                         'legend.fontsize': 8.3, 'legend.frameon': False, 'axes.unicode_minus': False,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42, 'savefig.facecolor': 'white',
                         'figure.facecolor': 'white'})


def canvas():
    return plt.figure(figsize=(WIDTH_MM/25.4, HEIGHT_MM/25.4), dpi=144)


def axis(fig, bounds, bare=False):
    plot = fig.add_axes(bounds)
    if bare:
        plot.set(xticks=[], yticks=[])
        plot.spines[['left', 'bottom']].set_visible(False)
    return plot


def label(fig, x, y, text, size=7.7, align='left', weight='normal'):
    fig.text(x, y, text, ha=align, va='center', fontsize=size, weight=weight)


def key(text, color, marker=None, face=None, line=True):
    return Line2D([], [], label=text, color=color, marker=marker, ms=4.65, lw=1.35,
                  mfc=face or color, mew=.65, ls='-' if line else 'none')


def swatch(text, color):
    return Patch(label=text, facecolor=color, edgecolor='none')


def legend(fig, handles, x=.5, y=.95):
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(x, y), ncol=len(handles),
               borderaxespad=0, handlelength=1.45, handletextpad=.47, columnspacing=1.08)


def percent(coord, ticks, decimals=0):
    coord.set_ticks(ticks)
    coord.set_major_formatter(PercentFormatter(1, decimals=decimals))


def signed_percent(value, _):
    return f'{value*100:g}%'


def mark_axis(plot, x=False, y=False):
    if x:
        plot.tick_params(axis='x', length=0, pad=3)
    if y:
        plot.tick_params(axis='y', length=0, pad=4)


def ranking(source, output):
    curves = read(source, 'pr_curves')
    metrics = read(source, 'model_metrics').set_index('model')
    fig = canvas()
    main = axis(fig, [.105, .394, .512, .494])
    diff = axis(fig, [.105, .159, .512, .192])
    comparison = axis(fig, [.79, .159, .177, .729], bare=True)
    series = [('refit', 'LightGBM', BL), ('xgb_full', 'XGBoost', ML), ('logistic', '逻辑回归', PL)]
    common = np.linspace(0, 1, 900)
    fixed = {}
    for name, _, edge in series:
        data = curves[curves.model == name].groupby('recall', sort=True).precision.last()
        fixed[name] = np.interp(common, data.index, data.to_numpy())
        main.plot(data.index, data, c=edge, lw=1.5 if name == 'refit' else 1.1, zorder=3)
    main.fill_between(common, fixed['refit'], fixed['logistic'], color=BLUE, alpha=.34, lw=0)
    base = metrics.loc['refit', 'fraud']/metrics.loc['refit', 'n']
    main.axhline(base, color=AX, lw=.65)
    main.set(xlim=(0, 1), ylim=(0, 1.035), xticks=[], ylabel='精确率')
    main.spines['bottom'].set_visible(False)
    percent(main.yaxis, [0, .25, .5, .75, 1])
    diff.axhline(0, c=AX, lw=.55, zorder=1)
    for model, color, edge in [('logistic', BLUE, BL), ('xgb_full', MINT, ML)]:
        values = fixed['refit']-fixed[model]
        diff.fill_between(common, 0, values, color=color, alpha=.65, lw=0, zorder=2)
        diff.plot(common, values, c=edge, lw=.85, zorder=3)
    max_gap = max(np.max(fixed['refit']-fixed[model]) for model in ('logistic', 'xgb_full'))
    min_gap = min(np.min(fixed['refit']-fixed[model]) for model in ('logistic', 'xgb_full'))
    diff.set(xlim=(0, 1), ylim=(min(-.065, min_gap-.02), max(.38, max_gap+.02)), xlabel='召回率', ylabel='精确率差')
    percent(diff.xaxis, [0, .25, .5, .75, 1])
    diff.set_yticks([0, .15, .30])
    diff.yaxis.set_major_formatter(FuncFormatter(signed_percent))
    legend(fig, [key(label_text, edge) for _, label_text, edge in series]+[key('总体欺诈率', AX)], .364, .951)
    labels = [('refit', '重拟合版', BLUE, BL), ('lgbm_full_127', '全字段 127 叶', BLUE, BL),
              ('xgb_full', 'XGBoost', MINT, ML), ('lgbm_full_63', '全字段 63 叶', BLUE, BL),
              ('lgbm_core_63', '核心字段 63 叶', LILAC, LL), ('logistic', '逻辑回归', PEACH, PL)]
    for index, (name, display, fill, edge) in enumerate(labels[::-1]):
        row = metrics.loc[name]
        comparison.hlines(index, row.ap_lo, row.ap_hi, color=edge, lw=1.15)
        comparison.scatter(row.ap, index, color=fill, edgecolor=edge, s=21, lw=.8, zorder=3)
        if np.isfinite(row.tune_ap):
            comparison.scatter(row.tune_ap, index, fc='white', ec=edge, s=19, marker='D', lw=.7, zorder=4)
        comparison.text(-.065, index, display, transform=comparison.get_yaxis_transform(), fontsize=7.25,
                        ha='right', va='center')
    comparison.set(xlim=(.35, .71), ylim=(-.58, 5.59), xticks=[.4, .5, .6, .7], xlabel='平均精确率（AP）')
    comparison.spines['bottom'].set_visible(True)
    legend(fig, [key('选型期', AX, 'D', 'white', False), key('留出期', BL, 'o', BLUE, False)], .835, .951)
    save(fig, output, '01_pr_profile')


def calibration(source, output):
    bins = read(source, 'calibration_bins').query('window == "holdout"').sort_values('bin')
    before = bins[bins.calibration == 'raw']
    after = bins[bins.calibration == 'platt']
    np.testing.assert_array_equal(before[['bin', 'n', 'fraud']], after[['bin', 'n', 'fraud']])
    fig = canvas()
    main = axis(fig, [.102, .165, .438, .714])
    residual = axis(fig, [.621, .165, .204, .677], bare=True)
    mass = axis(fig, [.855, .165, .113, .677], bare=True)

    def reliability(plot, first, second, extent):
        plot.plot([0, extent], [0, extent], c=AX, lw=.65)
        plot.hlines(first.observed_rate, first.mean_pred, second.mean_pred, color=MINT, lw=1.85)
        plot.scatter(first.mean_pred, first.observed_rate, fc='white', ec=PL, marker='s', s=17, lw=.75, zorder=3)
        plot.scatter(second.mean_pred, second.observed_rate, fc=MINT, ec=ML, s=19, lw=.7, zorder=4)

    reliability(main, before, after, 1)
    main.set(xlim=(-.03, 1.02), ylim=(-.03, 1.02), xlabel='分箱平均预测概率', ylabel='分箱观察欺诈率')
    percent(main.xaxis, [0, .25, .5, .75, 1])
    percent(main.yaxis, [0, .25, .5, .75, 1])
    window = main.inset_axes([.108, .59, .39, .374], zorder=6)
    reliability(window, before.iloc[:4], after.iloc[:4], .071)
    window.set(xlim=(-.006, .09), ylim=(-.004, .075))
    percent(window.xaxis, [0, .04, .08])
    percent(window.yaxis, [0, .03, .06])
    window.tick_params(labelsize=6.25, pad=1.7, length=1.65)
    legend(fig, [key('校准前', PL, 's', 'white', False), key('Platt 校准后', ML, 'o', MINT, False), key('理想校准', AX)], .313)
    prior = before.mean_pred-before.observed_rate
    adjusted = after.mean_pred-after.observed_rate
    levels = np.arange(7)[::-1]
    for plot in (residual, mass):
        plot.set(ylim=(-.56, 6.56))
        plot.hlines(levels-.5, 0, 1, transform=plot.get_yaxis_transform(), color=HAIR, lw=.47, zorder=0)
    residual.axvline(0, c=AX, lw=.6)
    residual.hlines(levels, prior, adjusted, color=MINT, lw=1.7)
    residual.scatter(prior, levels, fc='white', ec=PL, marker='s', s=17, lw=.75, zorder=3)
    residual.scatter(adjusted, levels, fc=MINT, ec=ML, s=19, lw=.7, zorder=4)
    residual.set(xlim=(-.118, .089), yticks=levels, yticklabels=[str(index) for index in before.bin], xlabel='校准误差（百分点）')
    residual.set_xticks([-.10, 0, .08], ['-10', '0', '8'])
    residual.spines['bottom'].set_visible(True)
    mark_axis(residual, y=True)
    label(fig, .604, .879, '箱', 7.5, 'right')
    mass.barh(levels, before.n/before.n.sum(), height=.46, color=BLUE, lw=0)
    mass.set(xlim=(0, .52), xlabel='交易占比')
    percent(mass.xaxis, [0, .25, .5])
    mass.spines['bottom'].set_visible(True)
    save(fig, output, '02_calibration_shift')


def rule_matrix(source, output):
    rules = read(source, 'rules_summary').query('window == "holdout"').sort_values('precision', ascending=True)
    segments = read(source, 'rules_products')
    strata = segments.drop_duplicates('product').set_index('product').sort_index()
    eligible = segments[segments.n >= 20]
    products = strata.index.tolist()
    fig = canvas()
    matrix = axis(fig, [.29, .166, .435, .564], bare=True)
    volume = axis(fig, [.099, .166, .12, .564], bare=True)
    certainty = axis(fig, [.759, .166, .204, .564], bare=True)
    marginal = axis(fig, [.29, .76, .435, .124], bare=True)
    levels = np.arange(len(rules))
    hits = int(eligible.n.max())
    classes = [(PEACH, PL), ('#E4F0F8', BL), (BLUE, BL), (MINT, ML)]
    legend(fig, [swatch(text, face) for text, (face, _) in zip(['<1', '1–<3', '3–<6', '≥6'], classes)], .627, .956)
    label(fig, .463, .956, '产品内提升度', 7.45, 'right')
    volume.set(xlim=(5000, 0), ylim=(-.5, 6.5), xlabel='命中量（笔）')
    volume.set_xticks([5000, 2500, 0], ['5,000', '2,500', '0'])
    volume.spines['bottom'].set_visible(True)
    certainty.set(xlim=(0, .94), ylim=(-.5, 6.5), xlabel='总体置信度')
    percent(certainty.xaxis, [0, .25, .5, .75])
    certainty.spines['bottom'].set_visible(True)
    matrix.set(xlim=(-.5, 4.5), ylim=(-.5, 6.5), xticks=np.arange(len(products)), xticklabels=products,
               yticks=levels, yticklabels=rules.rule_id, xlabel='产品类别')
    mark_axis(matrix, x=True, y=True)
    for y, row in zip(levels, rules.itertuples(index=False)):
        tone = MINT if row.visible else LILAC
        edge = ML if row.visible else LL
        volume.barh(y, row.n, height=.455, color=tone, lw=0)
        certainty.hlines(y, row.precision_lo, row.precision_hi, color=edge, lw=1.35)
        certainty.scatter(row.precision, y, c=tone, ec=edge, s=23, lw=.72, marker='s' if row.visible else 'o', zorder=3)
        for x, product in enumerate(products):
            cell = eligible[(eligible.rule_id == row.rule_id) & (eligible['product'] == product)]
            if cell.empty:
                matrix.add_patch(Rectangle((x-.473, y-.435), .946, .87, color=FAINT, lw=0))
                continue
            result = cell.iloc[0]
            fill, edge = classes[np.searchsorted([1, 3, 6], result.lift, side='right')]
            matrix.add_patch(Rectangle((x-.473, y-.435), .946, .87, color=fill, lw=0))
            matrix.add_patch(Rectangle((x-.40, y-.276), .80*np.sqrt(result.n/hits), .089, color=edge, lw=0))
            matrix.text(x, y+.115, f'{result.lift:.2f}', ha='center', va='center', fontsize=7.05)
    marginal.bar(np.arange(len(products)), strata.product_fraud/strata.product_n, width=.52, color=BLUE, lw=0)
    marginal.set(xlim=(-.5, 4.5), ylim=(0, .145))
    marginal.set_yticks([0, .10], ['0%', '10%'])
    mark_axis(marginal, y=True)
    label(fig, .733, .865, '产品欺诈率', 7.25)
    save(fig, output, '03_rule_matrix')


def intersection_counts(source, output, select):
    from fraud_models import load_source
    from fraud_rules import RULE_COLUMNS, predicates

    rules = read(source, 'rules_summary').query('window == "holdout"').set_index('rule_id')
    frame, bounds, _ = load_source(RULE_COLUMNS)
    holdout = slice(bounds[-2], bounds[-1])
    items = {item.label: item.mask[holdout] for item in predicates(frame, bounds[1])}
    fraud = frame.isFraud.to_numpy()[holdout] == 1
    masks = np.column_stack([np.logical_and.reduce([items[term] for term in rule.split(' AND ')])
                             for rule in rules.rule])
    np.testing.assert_array_equal(masks.sum(axis=0), rules.n)
    np.testing.assert_array_equal(masks[fraud].sum(axis=0), rules.fraud)
    bits = 1 << np.arange(len(rules))
    code = masks @ bits
    total_counts = np.bincount(code, minlength=2**len(rules))
    fraud_counts = np.bincount(code[fraud], minlength=len(total_counts))
    codes = np.flatnonzero(total_counts)
    intersections = pd.DataFrame({'mask': codes, 'n': total_counts[codes], 'fraud': fraud_counts[codes]})
    for rule_id, bit in zip(rules.index, bits):
        intersections[rule_id] = ((codes & bit) != 0).astype(int)
    intersections['match_count'] = intersections[list(rules.index)].sum(axis=1)
    intersections['non_fraud'] = intersections.n-intersections.fraud
    intersections = intersections.sort_values(['n', 'mask'], ascending=[False, True])
    selected = select(intersections[intersections['mask'] > 0])
    intersections['shown'] = intersections.index.isin(selected.index)
    intersections['display_order'] = pd.Series(range(1, len(selected)+1), index=selected.index, dtype='Int64')
    grouped = intersections.groupby(intersections.match_count.clip(upper=2))[['n', 'fraud']].sum().reindex([0, 1, 2])
    union = read(source, 'rules_union').set_index('segment')
    np.testing.assert_array_equal(grouped.to_numpy(), union.loc[['none', 'exactly_one', 'at_least_two'], ['n', 'fraud']])
    np.testing.assert_array_equal(grouped.iloc[1:].sum(), union.loc['any', ['n', 'fraud']])
    intersections.to_csv(output / 'source_data' / 'rule_intersections.csv', index=False, encoding='utf-8-sig')
    return rules.index, selected, grouped


def intersections(source, output):
    def select(nonempty):
        major = nonempty.head(10)
        remaining = nonempty.drop(major.index).query('n >= 50')
        rare = remaining.assign(rate=remaining.fraud/remaining.n).sort_values(['rate', 'n', 'mask'], ascending=[False, False, True]).head(2)
        return pd.concat([major, rare[major.columns]])

    rule_ids, records, grouped = intersection_counts(source, output, select=select)
    totals = read(source, 'rules_summary').query('window == "holdout"').set_index('rule_id').loc[rule_ids]
    fig = canvas()
    cells = axis(fig, [.297, .246, .669, .415], bare=True)
    groups = axis(fig, [.073, .246, .149, .415], bare=True)
    counts = axis(fig, [.297, .694, .669, .201])
    rates = axis(fig, [.297, .129, .669, .069], bare=True)
    shares = axis(fig, [.072, .726, .15, .137], bare=True)
    cols, rows = np.arange(len(records)), np.arange(len(rule_ids))
    bounds = (-.5, len(cols)-.5)
    for plot in (counts, cells, rates):
        plot.set_xlim(*bounds)
    counts.bar(cols, records.non_fraud, color=BLUE, lw=0, width=.62)
    counts.bar(cols, records.fraud, bottom=records.non_fraud, color=PEACH, lw=0, width=.62)
    counts.set(xticks=[], yticks=[0, 1500, 3000], yticklabels=['0', '1,500', '3,000'], ylim=(0, 3600))
    label(fig, .297, .95, '交集笔数', 7.65)
    legend(fig, [swatch('非欺诈', BLUE), swatch('欺诈', PEACH)], .628, .95)
    cells.set(ylim=(len(rows)-.5, -.5), yticks=rows, yticklabels=rule_ids)
    mark_axis(cells, y=True)
    for y in rows:
        if y % 2 == 0:
            cells.axhspan(y-.47, y+.47, color=FAINT, lw=0)
    for x, row in enumerate(records.itertuples(index=False)):
        chosen = [idx for idx, name in enumerate(rule_ids) if getattr(row, name)]
        color = BL if x < len(cols)-2 else PL
        cells.scatter(np.full(len(rows), x), rows, color='#D5E5EF', s=10, lw=0, zorder=1)
        cells.vlines(x, min(chosen), max(chosen), color=color, lw=1.2, zorder=2)
        cells.scatter(np.full(len(chosen), x), chosen, color=color, s=24, lw=0, zorder=3)
    groups.set(xlim=(5100, 0), ylim=(len(rows)-.5, -.5), xlabel='单规则笔数')
    groups.set_xticks([5000, 0], ['5,000', '0'])
    groups.spines['bottom'].set_visible(True)
    groups.barh(rows, totals.n, color=BLUE, height=.51, lw=0)
    rates.set(ylim=(0, 1))
    rate_colors = LinearSegmentedColormap.from_list('fraud', ['#F5F8FC', '#F7DFD6', '#E6A294'])
    for x, row in enumerate(records.itertuples(index=False)):
        value = row.fraud/row.n
        rates.add_patch(Rectangle((x-.462, 0), .924, 1, color=rate_colors(value), lw=0))
        rates.text(x, .5, f'{value:.0%}', ha='center', va='center', fontsize=6.7)
    label(fig, .281, .163, '组内欺诈率', 7.10, 'right')
    for plot in (counts, cells, rates):
        plot.axvline(len(cols)-2.5, color=HAIR, lw=.67)
    fraction = (grouped/grouped.sum()).to_numpy()
    label(fig, .147, .95, '命中层级构成', 7.45, 'center')
    shares.set(xlim=(0, 1), ylim=(-.65, 1.65), yticks=[1, 0], yticklabels=['全体', '欺诈'])
    mark_axis(shares, y=True)
    left = np.zeros(2)
    colors = [BLUE, MINT, PEACH]
    for span, color in zip(fraction, colors):
        shares.barh([1, 0], span, left=left, height=.54, color=color, lw=0)
        left += span
    legend(fig, [swatch('0 条', BLUE), swatch('1 条', MINT), swatch('≥2 条', PEACH)], .143, .691)
    save(fig, output, '04_intersection_atlas')


POLICIES = {
    'risk': ('概率优先', BLUE, BL),
    'net_value': ('净价值优先', MINT, ML),
    'risk_times_amount': ('概率 × 金额', PEACH, PL),
    'amount': ('金额优先', LILAC, LL),
}
