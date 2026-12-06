from itertools import combinations
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from evaluate_mining import HERE, FOCUS, top_indices, weighted_ap


def verify_algorithms():
    labels = np.array([1, 0, 0, 1, 0, 1, 0])
    prob = np.array([.8, .8, .9, .4, .4, .2, .1])
    days = np.array([0, 0, 1, 1, 2, 2, 2])
    weights = np.array([[1, 1, 1], [0, 2, 1], [1, 0, 2]])
    observed = weighted_ap(labels, prob, days, weights)
    expected = [average_precision_score(labels, prob, sample_weight=row[days]) for row in weights]
    np.testing.assert_allclose(observed, expected)
    benefit = np.array([-.2, .6, .7, 0., -.1, 3., .6])
    batches = [np.flatnonzero(days == day) for day in np.unique(days)]
    for cap in [1, 2, 3]:
        selected = top_indices(benefit, batches, cap, np.arange(len(benefit)), allow_idle=True)
        exact = sum(max(benefit[list(subset)].sum() for size in range(min(len(batch), cap)+1)
                        for subset in combinations(batch, size)) for batch in batches)
        np.testing.assert_allclose(benefit[selected].sum(), exact)


def verify_evidence():
    source = HERE / 'evidence'
    summary = json.loads((source / 'run_summary.json').read_text(encoding='utf-8'))
    windows = pd.read_csv(source / 'time_windows.csv')
    holdout = windows.query('window == "holdout"').iloc[0]
    assert windows.n.sum() == 590540 and windows.fraud.sum() == 20663
    assert holdout.n == 118108 and holdout.fraud == 4064 and holdout.observed_relative_days == 42
    assert (windows.t_first.to_numpy()[1:] > windows.t_last.to_numpy()[:-1]).all()
    assert summary['winner'] == max(summary['candidates'], key=lambda record: record['ap'])
    model = pd.read_csv(source / 'model_metrics.csv').set_index('model')
    assert len(model) == 7 and model.n.eq(holdout.n).all() and model.fraud.eq(holdout.fraud).all()
    assert model.loc['refit', 'ap'] > model.loc['logistic', 'ap']
    union = pd.read_csv(source / 'rules_union.csv').set_index('segment')
    assert union.loc[['none', 'any'], 'n'].sum() == holdout.n
    assert union.loc[['none', 'any'], 'fraud'].sum() == holdout.fraud
    assert union.loc[['exactly_one', 'at_least_two'], 'fraud'].sum() == union.loc['any', 'fraud']
    assert len(pd.read_csv(source / 'rules_summary.csv').query('window == "holdout"')) == 7
    frontier = pd.read_csv(source / 'decision_frontier.csv')
    budget = frontier.query('budget == @FOCUS and budget_type == "fraction"')
    daily = pd.read_csv(source / 'decision_daily.csv')
    assert len(budget) == 4 and budget.review.nunique() == 1
    for row in budget.itertuples():
        records = daily[daily.policy == row.policy]
        assert len(records) == 42 and records.total.sum() == holdout.n and records.total_fraud.sum() == holdout.fraud
        np.testing.assert_allclose(records.review, np.floor(records.total*FOCUS))
        np.testing.assert_allclose(records[['review', 'tp', 'fraud_amount', 'net_proxy']].sum(),
                                   [row.review, row.tp, row.fraud_amount, row.net_proxy])
        np.testing.assert_allclose(row.amount_capture, row.fraud_amount/holdout.fraud_amount)
    assert len(pd.read_csv(source / 'decision_scenarios.csv')) == 75
    print('Verified time bounds, rank selection, rule identities, daily capacity, policy sums, and resampling helpers.')


if __name__ == '__main__':
    verify_algorithms()
    verify_evidence()
