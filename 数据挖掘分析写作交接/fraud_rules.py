import argparse
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from fraud_models import HERE, SEED, load_source, write_csv

WINDOWS = ('fit', 'tune', 'calibration', 'holdout')
VISIBLE = ('ProductCD', 'card4', 'card6', 'device_group', 'email_pair', 'amount')
NUMERIC = [f'C{index}' for index in range(1, 15)] + [f'D{index}' for index in range(1, 16)]
RULE_COLUMNS = ['TransactionID', 'TransactionDT', 'isFraud', 'TransactionAmt', 'ProductCD', 'card4',
                'card6', 'HasIdentity', 'DeviceType', 'P_emaildomain', 'R_emaildomain', *NUMERIC]


def block_weights(days, length=7, draws=1000):
    day_grid = np.arange(days.min(), days.max()+1)
    day_index = days-day_grid[0]
    rng = np.random.default_rng(SEED + length)
    starts = rng.integers(0, len(day_grid)-length+1, size=(draws, int(np.ceil(len(day_grid)/length))))
    samples = (starts[:, :, None] + np.arange(length)).reshape(draws, -1)[:, :len(day_grid)]
    weights = np.asarray([np.bincount(row, minlength=len(day_grid)) for row in samples])
    return day_index, weights


def interval(values):
    return np.nanquantile(values, [.025, .975]).tolist()


@dataclass
class Item:
    field: str
    label: str
    mask: np.ndarray


def predicates(frame, fit_stop):
    result = []
    def add(field, label, mask):
        values = np.asarray(mask, dtype=bool)
        if values[:fit_stop].sum() >= .004*fit_stop:
            result.append(Item(field, label, values))

    for field in ['ProductCD', 'card4', 'card6']:
        text = frame[field].fillna('missing')
        for category in sorted(text.iloc[:fit_stop].unique()):
            add(field, f'{field}={category}', text == category)
    matched = frame.HasIdentity == 1
    add('device_group', 'identity unmatched', ~matched)
    for category in ['desktop', 'mobile', 'missing']:
        add('device_group', f'identity matched, device={category}', matched & (frame.DeviceType.fillna('missing') == category))
    sender, receiver = frame.P_emaildomain, frame.R_emaildomain
    add('email_pair', 'both email domains present and equal', sender.notna() & receiver.notna() & (sender == receiver))
    add('email_pair', 'both email domains present and different', sender.notna() & receiver.notna() & (sender != receiver))
    add('email_pair', 'payer domain only', sender.notna() & receiver.isna())
    add('email_pair', 'recipient domain only', sender.isna() & receiver.notna())
    add('email_pair', 'both email domains missing', sender.isna() & receiver.isna())
    amount = frame.TransactionAmt
    for low, high, label in [(0, 25, 'amt < 25'), (25, 100, '25 <= amt < 100'), (100, 250, '100 <= amt < 250'),
                              (250, np.inf, 'amt >= 250')]:
        add('amount', label, (amount >= low) & (amount < high))
    for field in NUMERIC:
        values = frame[field]
        observed = values.iloc[:fit_stop].dropna()
        if not len(observed):
            continue
        add(field, f'{field} missing', values.isna())
        add(field, f'{field}=0', values == 0)
        thresholds = sorted(set([float(observed.quantile(q, interpolation='higher')) for q in [.75, .9, .97]]))
        for limit in thresholds:
            add(field, f'{field}>{limit:g}', values > limit)
    return result


def pair_counts(matrix, labels):
    sparse = csr_matrix(matrix, dtype=np.int32)
    fraud = sparse[labels == 1]
    return (sparse.T @ sparse).toarray(), (fraud.T @ fraud).toarray()


def wilson_lower(hits, count):
    prob = hits / count
    z = 1.96
    return (prob + z*z/(2*count) - z*np.sqrt(prob*(1-prob)/count + z*z/(4*count*count))) / (1+z*z/count)


def select(items, matrix, y, fit_stop, dev_stop):
    fit_n, fit_pos = pair_counts(matrix[:fit_stop], y[:fit_stop])
    dev_n, dev_pos = pair_counts(matrix[fit_stop:dev_stop], y[fit_stop:dev_stop])
    fit_base = y[:fit_stop].mean()
    dev_base = y[fit_stop:dev_stop].mean()
    singles = [(i, i) for i in range(len(items))]
    pairs = [pair for pair in combinations(range(len(items)), 2) if items[pair[0]].field != items[pair[1]].field]
    candidates = []
    for left, right in singles + pairs:
        count_fit, hits_fit = int(fit_n[left, right]), int(fit_pos[left, right])
        count_dev, hits_dev = int(dev_n[left, right]), int(dev_pos[left, right])
        if count_fit < .004*fit_stop or hits_fit < 100 or hits_fit/count_fit < 2*fit_base:
            continue
        if count_dev < 150 or hits_dev < 25 or hits_dev/count_dev < 2*dev_base:
            continue
        if left != right:
            stronger = max(dev_pos[index, index]/dev_n[index, index] for index in [left, right])
            if hits_dev/count_dev < 1.10*stronger:
                continue
        score = float(wilson_lower(hits_dev, count_dev))
        visible = items[left].field in VISIBLE and items[right].field in VISIBLE
        candidates.append(dict(left=left, right=right, score=score, visible=visible,
                               terms=1 if left == right else 2, fit_n=count_fit, fit_fraud=hits_fit,
                               tune_n=count_dev, tune_fraud=hits_dev))
    candidates.sort(key=lambda row: (-row['score'], -row['tune_n'], row['left'], row['right']))
    chosen, chosen_masks = [], []
    for terms, visible, cap in [(2, True, 2), (2, False, 3), (1, None, 2)]:
        accepted = 0
        for row in candidates:
            if row['terms'] != terms or (visible is not None and row['visible'] != visible):
                continue
            left, right = row['left'], row['right']
            candidate = matrix[fit_stop:dev_stop, left] & matrix[fit_stop:dev_stop, right]
            if any((candidate & previous).sum() / (candidate | previous).sum() > .55 for previous in chosen_masks):
                continue
            chosen.append(row)
            chosen_masks.append(candidate)
            accepted += 1
            if accepted == cap:
                break
    if not chosen:
        raise ValueError('No stable rules survived the time split')
    return chosen, candidates, len(singles), len(pairs)


def summarize(mask, label, day_index=None, weights=None):
    hits = mask & (label == 1)
    count = int(mask.sum())
    fraud = int(hits.sum())
    rate = fraud/count if count else np.nan
    result = dict(n=count, fraud=fraud, precision=rate, lift=rate/label.mean(),
                  support=count/len(label), joint_support=fraud/len(label), recall=fraud/label.sum())
    if weights is not None:
        mask_day = np.bincount(day_index[mask], minlength=weights.shape[1])
        hit_day = np.bincount(day_index[hits], minlength=weights.shape[1])
        sums = weights @ mask_day
        rates = (weights @ hit_day) / np.where(sums == 0, np.nan, sums)
        result['precision_lo'], result['precision_hi'] = interval(rates)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=HERE / 'evidence')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frame, bounds, _ = load_source(RULE_COLUMNS)
    y = frame.isFraud.to_numpy()
    items = predicates(frame, bounds[1])
    matrix = np.column_stack([item.mask for item in items])
    chosen, candidates, single_count, pair_count = select(items, matrix, y, bounds[1], bounds[2])
    holdout = slice(bounds[3], bounds[4])
    day_index, weights = block_weights(frame.TransactionDT.to_numpy()[holdout]//86400)
    product = frame.ProductCD.to_numpy()[holdout]
    product_members = {group: product == group for group in sorted(set(product))}
    holdout_labels = y[holdout]
    rows, product_rows, week_rows, product_week_rows, masks = [], [], [], [], []
    for number, row in enumerate(chosen, 1):
        left, right = row['left'], row['right']
        rule = items[left].label if left == right else f'{items[left].label} AND {items[right].label}'
        code = f'R{number:02}'
        mask = matrix[:, left] & matrix[:, right]
        masks.append(mask)
        for name, start, stop in zip(WINDOWS, bounds, bounds[1:]):
            kwargs = dict(day_index=day_index, weights=weights) if name == 'holdout' else {}
            rows.append(dict(rule_id=code, rule=rule, terms=row['terms'], visible=row['visible'], window=name,
                             tune_wilson_lower=row['score'], **summarize(mask[start:stop], y[start:stop], **kwargs)))
        holdout_mask = mask[holdout]
        for group, member in product_members.items():
            product_rows.append(dict(rule_id=code, product=group, product_n=int(member.sum()),
                                     product_fraud=int(holdout_labels[member].sum()),
                                     **summarize(holdout_mask[member], holdout_labels[member])))
        for week in sorted(set(day_index//7)):
            week_member = day_index//7 == week
            week_rows.append(dict(rule_id=code, week=int(week+1), week_n=int(week_member.sum()),
                                  **summarize(holdout_mask[week_member], holdout_labels[week_member])))
            for group, product_member in product_members.items():
                member = week_member & product_member
                hits_in_group = member & holdout_mask
                product_week_rows.append(dict(rule_id=code, product=group, week=int(week+1),
                                              product_n=int(member.sum()), product_fraud=int(holdout_labels[member].sum()),
                                              n=int(hits_in_group.sum()), fraud=int(holdout_labels[hits_in_group].sum())))
    hits = np.column_stack(masks).sum(axis=1)
    unique = [dict(segment=segment, **summarize(mask[holdout], y[holdout], day_index, weights))
              for segment, mask in [('none', hits == 0), ('any', hits >= 1), ('exactly_one', hits == 1),
                                    ('at_least_two', hits >= 2)]]
    write_csv(rows, args.out / 'rules_summary.csv')
    write_csv(product_rows, args.out / 'rules_products.csv')
    write_csv(week_rows, args.out / 'rules_weeks.csv')
    write_csv(product_week_rows, args.out / 'rules_product_weeks.csv')
    write_csv(unique, args.out / 'rules_union.csv')
    write_csv([{**row, 'left': items[row['left']].label, 'right': items[row['right']].label} for row in candidates],
              args.out / 'rules_candidates.csv')
    counts = dict(single_items=single_count, pairs=pair_count, eligible=len(candidates),
                  eligible_single=sum(row['terms'] == 1 for row in candidates), selected=len(chosen))
    (args.out / 'rules_search.json').write_text(json.dumps(counts, indent=2), encoding='utf-8')
    print(counts, flush=True)
    print(pd.DataFrame(rows).query('window == "holdout"')[['rule_id', 'rule', 'n', 'fraud', 'precision', 'lift']].to_string(index=False))
    print(pd.DataFrame(unique).to_string(index=False))


if __name__ == '__main__':
    main()
