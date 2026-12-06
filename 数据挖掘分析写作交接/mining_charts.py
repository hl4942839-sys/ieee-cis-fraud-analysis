import argparse
from itertools import combinations
from pathlib import Path

from chart_layouts import (AX, HAIR, ML, MINT, POLICIES, WARM, axis, canvas,
                            label, legend, mark_axis, read, save, style)
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from model_ranking_chart import ranking
from rule_product_chart import plot_rule_products
from rule_intersection_chart import intersections
from calibration_rule_charts import plot_calibration
from policy_sensitivity import EVIDENCE, FRICTIONS, GRID_FILE, OUTPUT, RECOVERY_RATES, VALUES, verify_grid
from fraud_rules import block_weights, write_csv


MARKERS = dict(zip(POLICIES, ('o', 'D', '^', 's')))
OFFSETS = dict(zip(POLICIES, (.325, .109, -.109, -.325)))
ROW_LIMITS = (-.52, 6.52)
BALANCED_BOUNDS = (.080, .187, .390, .645)


def row_backdrop(plot, rows, focus):
    plot.axhspan(focus - .49, focus + .49, color=WARM, lw=0, zorder=0)
    for row in rows[:-1]:
        plot.axhline(row - .5, color=HAIR, lw=.40, zorder=0)


def butterfly(fig, quotas, data, rows, focus, bounds):
    left, _, width, _ = bounds
    plot = axis(fig, bounds, bare=True)
    plot.set(ylim=ROW_LIMITS, xlim=(-.84, .84), yticks=rows, yticklabels=[f'{quota:.1%}'.replace('.0%', '%') for quota in quotas])
    plot.set_xticks([-.8, -.4, 0, .4, .8], ['80%', '40%', '0%', '40%', '80%'])
    mark_axis(plot, y=True)
    plot.spines['bottom'].set_visible(True)
    row_backdrop(plot, rows, focus)
    plot.axvline(0, color=AX, lw=.60, zorder=1)
    for name, (_, face, edge) in POLICIES.items():
        highlight = [edge if row == focus else 'none' for row in rows]
        for values in (-data[name].recall, data[name].amount_capture):
            plot.barh(rows + OFFSETS[name], values, height=.19, color=face, edgecolor=highlight, lw=.44)
    label(fig, left - .014, .895, '日配额', 8.4, 'right')
    label(fig, left + width / 4, .895, '欺诈笔数覆盖率', 9, 'center')
    label(fig, left + width * 3 / 4, .895, '欺诈金额覆盖率', 9, 'center')


def curves(fig, quotas, data, bounds):
    left, _, width, _ = bounds
    plot = axis(fig, bounds)
    nominal = quotas * 100
    plot.set(xlim=(.16, 10.34), ylim=(0, 170), yticks=[0, 40, 80, 120, 160])
    plot.set_xticks([.5, 3, 5, 7.5, 10], ['0.5%', '3%', '5%', '7.5%', '10%'])
    plot.tick_params(axis='both', labelsize=8.8)
    plot.set_axisbelow(True)
    plot.grid(axis='y', color=HAIR, lw=.40)
    plot.axvspan(2.71, 3.29, color=WARM, lw=0, zorder=0)
    plot.fill_between(nominal, data['net_value'].net_proxy.to_numpy() / 1000,
                      data['risk'].net_proxy.to_numpy() / 1000, color=MINT, alpha=.31, lw=0)
    for name, (_, face, edge) in POLICIES.items():
        values = data[name].net_proxy.to_numpy() / 1000
        positions = [1, 2, 3, 4, 5] if name == 'risk_times_amount' else list(range(len(nominal)))
        plot.plot(nominal, values, marker=MARKERS[name], markevery=positions, ms=3.8, lw=1.15,
                  color=edge, mfc=face, mew=.48, zorder=2)
        focus = np.flatnonzero(np.isclose(nominal, 3))[0]
        plot.scatter(3, values[focus], marker=MARKERS[name], s=23, fc=face, ec=edge, lw=.62, zorder=3)
    label(fig, left + width / 2, .895, '净价值代理（千美元等值）', 9, 'center')
    label(fig, left + width / 2, .095, '日配额', 8.5, 'center')


def check_labels(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = list(fig.texts)
    for plot in fig.axes:
        texts.extend([plot.xaxis.label, plot.yaxis.label, *plot.get_xticklabels(), *plot.get_yticklabels()])
    for item in fig.legends:
        texts.extend(item.get_texts())
    bounds = [(text.get_text(), text.get_window_extent(renderer)) for text in texts if text.get_visible() and text.get_text()]
    for (first, a), (second, b) in combinations(bounds, 2):
        if a.padded(-.5).overlaps(b.padded(-.5)):
            raise ValueError(f'Label overlap: {first!r} and {second!r}')


def review(source, output):
    frame = read(source, 'decision_frontier').query('budget_type == "fraction"')
    quotas = np.sort(frame.budget.unique())
    data = {name: frame[frame.policy == name].set_index('budget').loc[quotas] for name in POLICIES}
    rows = np.arange(len(quotas))[::-1]
    focus = rows[np.flatnonzero(np.isclose(quotas, .03))[0]]
    if len(rows) != 7 or data['risk'].loc[.03, 'review'] != 3521:
        raise ValueError('Unexpected quota grid or review count')
    for item in data.values():
        np.testing.assert_array_equal(item.review, data['risk'].review)
    frame.assign(delta_vs_risk=frame.net_proxy - frame.budget.map(data['risk'].net_proxy)).to_csv(
        output / 'source_data' / 'review_frontier.csv', index=False, encoding='utf-8-sig')
    fig = canvas()
    butterfly(fig, quotas, data, rows, focus, BALANCED_BOUNDS)
    left, bottom, width, height = BALANCED_BOUNDS
    curves(fig, quotas, data, (1 - left - width, bottom, width, height))
    handles = [Line2D([], [], color=edge, label=text, marker=MARKERS[name], mfc=face, ms=4.3, mew=.55, lw=.85,
                      ls='-') for name, (text, face, edge) in POLICIES.items()]
    legend(fig, handles, .5, .054)
    check_labels(fig)
    save(fig, output, '05_review_value_curves')


def intervals(fig, source, output, point):
    daily = read(source, 'decision_daily').pivot(index='relative_day', columns='policy', values='net_proxy').sort_index()
    delta = daily.net_value - daily.risk
    reference = read(source, 'decision_deltas').query(
        'policy == "net_value" and comparison == "risk" and metric == "net_proxy"').set_index('block_days')
    plot = axis(fig, [.514, .137, .443, .165], bare=True)
    draws = []
    for row, length in zip((2, 1, 0), (3, 7, 14)):
        indices, weights = block_weights(delta.index.to_numpy(dtype=int), length=length)
        samples = weights @ np.bincount(indices, weights=delta, minlength=weights.shape[1])
        quantiles = np.quantile(samples, [.025, .10, .25, .75, .90, .975])
        np.testing.assert_allclose([point, quantiles[0], quantiles[-1]],
                                   reference.loc[length, ['delta', 'lo', 'hi']].to_numpy(dtype=float), rtol=0, atol=1e-6)
        draws.extend(dict(block_days=length, draw=index, net_value_delta_vs_risk=value)
                     for index, value in enumerate(samples, 1))
        for start, end, color, width in ((0, 5, ML, 1.05), (1, 4, MINT, 4.7), (2, 3, ML, 2.5)):
            plot.hlines(row, quantiles[start] / 1000, quantiles[end] / 1000, color=color, lw=width)
        plot.scatter(point / 1000, row, fc='white', ec=ML, lw=.8, s=24, zorder=3)
    plot.set(xlim=(0, 28), ylim=(-.5, 2.5), yticks=[2, 1, 0], yticklabels=['3 日', '7 日', '14 日'],
             xticks=[0, 5, 10, 15, 20, 25], xlabel='基础情景净价值差（千美元等值）')
    plot.tick_params(axis='both', labelsize=8.4)
    mark_axis(plot, y=True)
    plot.spines['bottom'].set_visible(True)
    write_csv(draws, output / 'source_data' / 'decision_block_draws.csv')


def sensitivity(source, output):
    grid_dir = output / 'source_data'
    if not (grid_dir / GRID_FILE).is_file():
        grid_dir = OUTPUT / 'source_data'
    cases = read(grid_dir, Path(GRID_FILE).stem)
    verify_grid(cases, source)
    if grid_dir != output / 'source_data':
        write_csv(cases, output / 'source_data' / GRID_FILE)
    base = cases.set_index(['friction', 'case_value', 'rho']).loc[(5, 30, .3), 'delta_vs_risk']
    fig = canvas()
    palette = LinearSegmentedColormap.from_list('value_delta', ['#F0F5FB', '#B8D8EE', '#91CEC5', '#629FA0'])
    scale = Normalize(0, 110)
    if not cases.delta_vs_risk.between(0, 110000).all():
        raise ValueError('Dense grid falls outside the shared color scale')
    rate_edges = (np.arange(len(RECOVERY_RATES) + 1) - .5) * 5
    value_edges = (np.arange(len(VALUES) + 1) - .5) * 5
    for index, friction in enumerate(FRICTIONS):
        data = cases.loc[cases.friction == friction].pivot(index='case_value', columns='rho', values='delta_vs_risk')
        left = .110 + .297 * index
        panel = axis(fig, [left, .447, .254, .448], bare=True)
        panel.pcolormesh(rate_edges, value_edges, data.loc[list(VALUES), list(RECOVERY_RATES)].to_numpy() / 1000,
                         cmap=palette, norm=scale, edgecolors=(1, 1, 1, .70), linewidth=.14, rasterized=False)
        panel.set(xlim=(rate_edges[0], rate_edges[-1]), ylim=(value_edges[0], value_edges[-1]))
        panel.set_xticks([0, 25, 50, 75, 100], ['0%', '25%', '50%', '75%', '100%'])
        if index == 0:
            panel.set(yticks=[0, 30, 60, 90, 120], ylabel='单案价值（美元）')
        mark_axis(panel, x=True, y=True)
        panel.tick_params(axis='both', labelsize=8.4)
        label(fig, left + .127, .944, f'摩擦成本 {friction} 美元', 9.2, 'center')
    label(fig, .534, .363, '欺诈金额可回收比例', 9, 'center')
    band = axis(fig, [.113, .184, .280, .046], bare=True)
    steps = np.linspace(0, 110, 111)
    for low, high in zip(steps[:-1], steps[1:]):
        band.add_patch(Rectangle((low, 0), high - low, 1, fc=palette(scale((high + low) / 2)), lw=0))
    band.set(xlim=(0, 110), ylim=(0, 1), xticks=[0, 25, 50, 75, 110])
    band.tick_params(axis='x', labelsize=8.4, length=0, pad=3)
    label(fig, .253, .266, '净价值差（千美元等值）', 8.8, 'center')
    intervals(fig, source, output, base)
    check_labels(fig)
    save(fig, output, '06_value_sensitivity_dense')


def main():
    parser = argparse.ArgumentParser(description='Generate the six data mining charts.')
    parser.add_argument('--source', type=Path, default=EVIDENCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--only', nargs='+', type=int, choices=range(1, 7))
    args = parser.parse_args()
    style()
    (args.output / 'source_data').mkdir(parents=True, exist_ok=True)
    plots = (ranking, plot_calibration, plot_rule_products, intersections, review, sensitivity)
    for number in args.only or range(1, 7):
        plots[number - 1](args.source, args.output)
        print(f'{number:02d} {plots[number - 1].__name__}: PNG, SVG, PDF', flush=True)


if __name__ == '__main__':
    main()
