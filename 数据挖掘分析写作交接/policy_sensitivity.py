import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from evaluate_mining import FOCUS, HERE, REVIEW_COST, load_source, policy_stats, realized, top_indices, write_csv


VALUES = tuple(range(0, 121, 5))
RECOVERY_RATES = tuple(step / 20 for step in range(21))
FRICTIONS = (0, 5, 15)
EVIDENCE = HERE / 'evidence'
OUTPUT = HERE / 'figures_final'
KEYS = ['case_value', 'rho', 'friction']
GRID_FILE = 'decision_scenarios_dense.csv'


def replay(work, source):
    summary = json.loads((source / 'run_summary.json').read_text(encoding='utf-8'))
    columns = ['TransactionID', 'TransactionDT', 'isFraud', 'TransactionAmt']
    frame, bounds, _ = load_source(columns)
    np.testing.assert_array_equal(bounds, summary['time_bounds'])
    holdout = frame.iloc[bounds[3]:]
    refit = np.load(work / 'refit.npy', allow_pickle=False)
    if refit.shape != (bounds[4] - bounds[2],):
        raise ValueError('Frozen prediction array does not match the calibration and holdout windows')
    raw = refit[bounds[3] - bounds[2]:]
    platt = summary['platt']
    probability = expit(platt['intercept'] + platt['slope'] * logit(np.clip(raw, 1e-7, 1 - 1e-7)))
    labels = holdout.isFraud.to_numpy()
    amount = holdout.TransactionAmt.to_numpy()
    ids = holdout.TransactionID.to_numpy()
    days = holdout.TransactionDT.to_numpy() // 86400
    batches = [np.flatnonzero(days == day) for day in np.unique(days)]
    risk = top_indices(probability, batches, FOCUS, ids)
    largest = top_indices(amount, batches, FOCUS, ids)

    rows = []
    for value, rate, friction in product(VALUES, RECOVERY_RATES, FRICTIONS):
        utility = realized(labels, amount, value, rate, REVIEW_COST, friction)
        score = probability * (value + rate * amount) - REVIEW_COST - (1 - probability) * friction
        chosen = top_indices(score, batches, FOCUS, ids)
        stats = policy_stats(chosen, labels, amount, utility)
        rows.append(dict(case_value=value, rho=rate, friction=friction, review_cost=REVIEW_COST,
                         **stats, delta_vs_risk=stats['net_proxy'] - utility[risk].sum(),
                         delta_vs_amount=stats['net_proxy'] - utility[largest].sum()))
    return pd.DataFrame(rows)


def verify_grid(grid, source):
    indexed = grid.set_index(KEYS).sort_index()
    expected = pd.MultiIndex.from_product((VALUES, RECOVERY_RATES, FRICTIONS), names=KEYS)
    pd.testing.assert_index_equal(indexed.index, expected, exact=False)
    old = pd.read_csv(source / 'decision_scenarios.csv').set_index(KEYS).sort_index()
    np.testing.assert_allclose(indexed.loc[old.index, old.columns], old, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(indexed.review, np.full(len(expected), 3521))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', type=Path, required=True, help='Frozen refit.npy directory')
    parser.add_argument('--source', type=Path, default=EVIDENCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    grid = replay(args.work, args.source)
    verify_grid(grid, args.source)
    data_dir = args.output / 'source_data'
    data_dir.mkdir(parents=True, exist_ok=True)
    write_csv(grid, data_dir / GRID_FILE)
    differences = grid.delta_vs_risk
    print(f'Replayed {len(grid)} cases; reconciled all 75 prior cases; '
          f'net-value delta range [{differences.min():.2f}, {differences.max():.2f}]; '
          f'{(differences > 1e-6).sum()} positive, {(differences < -1e-6).sum()} negative.')


if __name__ == '__main__':
    main()
