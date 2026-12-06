from pathlib import Path

from chart_layouts import BL, BLUE, HAIR, LILAC, LL, MINT, ML, PEACH, PL, axis, key, label, legend, percent, read, save
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np


WIDTH_MM, HEIGHT_MM, SIDE_MM = 184, 162, 59
LEFT_MM, RIGHT_MM, UPPER_MM, LOWER_MM = 26.5, 112, 87.5, 14
SOURCE_DATA = Path(__file__).resolve().parent / 'figures_final' / 'source_data'
MODELS = {
    'refit': ('重拟合 LightGBM', BLUE, BL, 'o'),
    'lgbm_full_127': ('原版 LightGBM', LILAC, LL, 's'),
    'xgb_full': ('XGBoost', MINT, ML, 'D'),
    'logistic': ('逻辑回归', PEACH, PL, '^'),
}
CONTRASTS = tuple(MODELS)[1:]
TARGETS = (.25, .50, .75)


def load_figure_data(source):
    series = read(source, 'pr_curves')
    curves = {}
    for name in MODELS:
        curve = series.loc[series.model == name].groupby('recall', sort=True).precision.last()
        if curve.index[0] != 0 or curve.index[-1] != 1 or not (np.diff(curve.index) > 0).all():
            raise ValueError(f'PR recall grid missing endpoints or not ordered: {name}')
        curves[name] = curve

    metrics = read(source, 'model_metrics').set_index('model').loc[list(MODELS)]
    assert metrics.n.nunique() == metrics.fraud.nunique() == 1
    ap = metrics[['ap', 'ap_lo', 'ap_hi']] * 100
    gains = read(SOURCE_DATA, 'paired_ap').set_index('comparison').loc[list(CONTRASTS), ['delta_ap', 'lo', 'hi']] * 100
    np.testing.assert_allclose(gains.delta_ap, ap.loc['refit', 'ap'] - ap.loc[list(CONTRASTS), 'ap'], atol=1e-9)
    operations = read(SOURCE_DATA, 'recall_operations')
    np.testing.assert_allclose(operations.recall, operations.target_recall, atol=1/metrics.fraud.iloc[0], rtol=0)
    np.testing.assert_array_equal(operations.false_alerts + operations.fraud, operations.reviews)
    np.testing.assert_array_equal(operations.fraud, np.ceil(operations.target_recall * metrics.fraud.iloc[0]))
    np.testing.assert_allclose(operations.precision, operations.fraud / operations.reviews, atol=1e-12, rtol=0)
    counts = operations.pivot(index='model', columns='target_recall', values='false_alerts').loc[list(MODELS), list(TARGETS)]
    operating_point = operations.loc[operations.target_recall == .50].set_index('model')[['recall', 'precision']]
    assert counts.to_numpy().max() < 25000
    return curves, ap, gains, counts, operating_point


def square(fig, left, bottom, *, bare=False):
    return axis(fig, [left / WIDTH_MM, bottom / HEIGHT_MM,
                      SIDE_MM / WIDTH_MM, SIDE_MM / HEIGHT_MM], bare=bare)


def title(fig, plot, text):
    bounds = plot.get_position()
    label(fig, (bounds.x0 + bounds.x1) / 2, bounds.y1 + 3.5 / HEIGHT_MM,
          text, size=9, align='center')


def pr_plot(plot, curves, operating_point):
    for name in reversed(MODELS):
        _, face, edge, marker = MODELS[name]
        curve = curves[name]
        plot.plot(curve.index, curve, color=edge, lw=1.48 if name == 'refit' else 1.08, zorder=3)
        recall, precision = operating_point.loc[name]
        plot.scatter(recall, precision, s=13, marker=marker, fc=face, ec=edge, lw=.7, zorder=4)
    plot.set(xlim=(0, 1.012), ylim=(0, 1.035))


def recall_trajectories(plot, counts):
    plot.set(xlim=(.20, .80), yscale='log', ylim=(74, 30500), xlabel='召回率', ylabel='对数刻度')
    plot.yaxis.label.set_size(8.4)
    percent(plot.xaxis, TARGETS)
    plot.set_yticks([100, 1000, 10000], ['100', '1,000', '10,000'])
    plot.yaxis.set_minor_locator(NullLocator())
    plot.set_axisbelow(True)
    plot.yaxis.grid(color=HAIR, lw=.42)
    for name, row in reversed(list(counts.iterrows())):
        _, face, edge, marker = MODELS[name]
        plot.plot(TARGETS, row.to_numpy(), color=edge,
                  lw=1.14 if name == 'refit' else .91, marker=marker, ms=4,
                  mfc=face, mec=edge, mew=.68)


def interval_axis(plot, limits, rows, ticks, percentage=False):
    plot.set(xlim=limits, ylim=rows, xticks=ticks)
    if percentage:
        plot.set_xticks(ticks, [f'{value}%' for value in ticks])
    plot.spines['bottom'].set_visible(True)
    plot.tick_params(axis='x', labelsize=8.1, length=2, pad=2)


def point_interval(plot, row, name, values):
    point, low, high = values
    _, face, edge, marker = MODELS[name]
    plot.hlines(row, low, high, color=edge, lw=1.18, zorder=2)
    plot.vlines([low, high], row - .068, row + .068, color=edge, lw=.78, zorder=2)
    plot.scatter(point, row, s=22, marker=marker, fc=face, ec=edge, lw=.72, zorder=3)


def score_intervals(fig, plot, data, *, percentage):
    rows = range(len(data) - 1, -1, -1)
    row_limits = (-.48, len(data) - .48)
    if percentage:
        title(fig, plot, '留出期 AP')
        interval_axis(plot, (35, 62), row_limits, (40, 50, 60), percentage=True)
    else:
        title(fig, plot, '重拟合 LightGBM 的 AP 增益（百分点）')
        interval_axis(plot, (0, 19.7), row_limits, (0, 5, 10, 15))
    for row, (name, values) in zip(rows, data.iterrows()):
        point_interval(plot, row, name, values.to_numpy())


def finish(fig, output, stem):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = list(fig.texts)
    for plot in fig.axes:
        texts.extend([*plot.texts, plot.xaxis.label, plot.yaxis.label, *plot.get_xticklabels(), *plot.get_yticklabels()])
    for item in fig.legends:
        texts.extend(item.get_texts())
    bounds = [(text.get_text(), text.get_window_extent(renderer)) for text in texts if text.get_visible() and text.get_text()]
    for index, (text, extent) in enumerate(bounds):
        if not (fig.bbox.contains(*extent.min) and fig.bbox.contains(*extent.max)):
            raise ValueError(f'Text outside canvas: {stem}: {text!r}')
        for other, other_extent in bounds[index + 1:]:
            if extent.padded(-.35).overlaps(other_extent.padded(-.35)):
                raise ValueError(f'Label overlap in {stem}: {text!r} and {other!r}')
    save(fig, output, stem)


def ranking(source, output):
    curves, ap, gains, counts, operating_point = load_figure_data(source)
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), dpi=144)
    pr = square(fig, LEFT_MM, UPPER_MM)
    absolute = square(fig, RIGHT_MM, UPPER_MM, bare=True)
    alerts = square(fig, LEFT_MM, LOWER_MM)
    paired = square(fig, RIGHT_MM, LOWER_MM, bare=True)
    legend(fig, [key(text, edge, marker, face) for text, face, edge, marker in MODELS.values()], .5, 1 - 4.5 / HEIGHT_MM)
    pr_plot(pr, curves, operating_point)
    percent(pr.xaxis, (0, .25, .50, .75, 1))
    percent(pr.yaxis, (0, .25, .50, .75, 1))
    pr.tick_params(axis='both', labelsize=8.1, length=2, pad=2)
    pr.tick_params(axis='y', pad=5)
    pr.set_ylabel('精确率')
    pr.set_xlabel('召回率', labelpad=1.5)
    score_intervals(fig, absolute, ap, percentage=True)
    title(fig, alerts, '固定召回率下的误报（笔）')
    alerts.tick_params(axis='both', labelsize=8.1, length=2, pad=2)
    recall_trajectories(alerts, counts)
    score_intervals(fig, paired, gains, percentage=False)
    fig.canvas.draw()
    dimensions = [(plot.bbox.width, plot.bbox.height) for plot in fig.axes]
    np.testing.assert_allclose(dimensions, np.full((4, 2), SIDE_MM * fig.dpi / 25.4), atol=1e-8, rtol=0)
    finish(fig, output, '01_pr_profile')
