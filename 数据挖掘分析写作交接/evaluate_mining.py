import argparse
import hashlib
import json
from pathlib import Path
import platform
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import sklearn
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, precision_recall_curve

from fraud_models import HERE, SEED, load_source, scores, write_csv
from fraud_rules import WINDOWS, block_weights, interval

BUDGETS = (.005, .01, .02, .03, .05, .075, .10)
CASE_VALUE, RECOVERY, REVIEW_COST, FRICTION = 30., .30, 2., 5.
FOCUS = .03
POLICIES = ('amount', 'risk', 'risk_times_amount', 'net_value')
SOURCE_COLS = ['TransactionID', 'TransactionDT', 'isFraud', 'TransactionAmt', 'ProductCD', 'HasIdentity']


def weighted_ap(y, score, day_index, weights):
    order = np.argsort(-score, kind='stable')
    ranks = score[order]
    pos = y[order]
    days = day_index[order]
    ends = np.r_[np.flatnonzero(np.diff(ranks)), len(ranks)-1]
    result = []
    for draw in weights:
        mass = draw[days]
        tp = np.cumsum(mass*pos)[ends]
        total = np.cumsum(mass)[ends]
        precision = np.divide(tp, total, out=np.zeros(len(total)), where=total != 0)
        result.append(np.sum(np.diff(tp, prepend=0)*precision)/tp[-1] if tp[-1] else np.nan)
    return np.asarray(result)


def calibrated(refit, labels, cal_size):
    probability = np.clip(refit, 1e-7, 1-1e-7)
    base_logit = logit(probability).reshape(-1, 1)
    model = LogisticRegression(C=1e6, solver='lbfgs', max_iter=500, tol=1e-10)
    model.fit(base_logit[:cal_size], labels[:cal_size])
    if model.coef_[0, 0] <= 0:
        raise ValueError('Expected calibration to preserve ranking')
    platt = model.predict_proba(base_logit)[:, 1]
    isotonic = IsotonicRegression(out_of_bounds='clip').fit(probability[:cal_size], labels[:cal_size])
    iso = isotonic.predict(probability)
    return {'raw': refit, 'platt': platt, 'isotonic_reference': iso}, {
        'intercept': float(model.intercept_[0]), 'slope': float(model.coef_[0, 0])}


def calibration_tables(prob, y, cal_size, out):
    metrics, bins = [], []
    for name, predicted in prob.items():
        edges = np.unique(np.r_[0, np.quantile(predicted[:cal_size], [.5, .75, .9, .95, .97, .99]), 1])
        for window, sl in [('calibration_in_sample', slice(None, cal_size)), ('holdout', slice(cal_size, None))]:
            p, labels = predicted[sl], y[sl]
            metrics.append(dict(window=window, calibration=name, n=len(p), fraud=int(labels.sum()),
                                prevalence=labels.mean(), mean_pred=p.mean(), brier=brier_score_loss(labels, p),
                                log_loss=log_loss(labels, p)))
            assignment = np.searchsorted(edges[1:-1], p, side='right')
            for idx, (lower, upper) in enumerate(zip(edges, edges[1:])):
                mask = assignment == idx
                if mask.any():
                    bins.append(dict(window=window, calibration=name, bin=idx+1, lower=lower, upper=upper,
                                     n=int(mask.sum()), fraud=int(labels[mask].sum()),
                                     mean_pred=p[mask].mean(), observed_rate=labels[mask].mean()))
    write_csv(metrics, out / 'calibration_metrics.csv')
    write_csv(bins, out / 'calibration_bins.csv')


def write_daily_calibration(days, labels, raw, platt, out):
    day_index = days - days.min()
    counts = np.bincount(day_index)
    if len(counts) != 42 or np.any(counts == 0):
        raise ValueError('Expected one contiguous 42-day holdout window.')
    write_csv({
        'day': np.arange(1, len(counts) + 1),
        'n': counts,
        'fraud': np.bincount(day_index, weights=labels).astype(int),
        'raw_error_pp': 100 * (np.bincount(day_index, weights=raw - labels) / counts),
        'platt_error_pp': 100 * (np.bincount(day_index, weights=platt - labels) / counts),
    }, out / 'calibration_daily.csv')


def estimate_models(models, y, frame, selection, out):
    days = frame.TransactionDT.to_numpy()//86400
    day_index, weights = block_weights(days)
    development = {row['model']: row for row in selection['candidates']}
    rows, curve, group_rows, replicates = [], [], [], {}
    for name, pred in models.items():
        stat = scores(y, pred)
        replicates[name] = weighted_ap(y, pred, day_index, weights) if name != 'amount' else None
        if replicates[name] is not None:
            ap_lo, ap_hi = interval(replicates[name])
        else:
            ap_lo, ap_hi = None, None
        tuning = development.get(name, {})
        rows.append(dict(model=name, n=len(y), fraud=int(y.sum()), tune_ap=tuning.get('ap'),
                         tune_roc_auc=tuning.get('roc_auc'), rounds=tuning.get('rounds', selection['winner']['rounds']),
                         **stat, ap_lo=ap_lo, ap_hi=ap_hi))
        precision, recall, threshold = precision_recall_curve(y, pred)
        points = np.unique(np.r_[np.arange(0, len(recall), max(1, len(recall)//1500)), np.arange(max(0, len(recall)-180), len(recall))])
        for idx in points:
            curve.append(dict(model=name, recall=recall[idx], precision=precision[idx],
                              threshold=threshold[idx] if idx < len(threshold) else None))
        for group, values in [('product', frame.ProductCD.to_numpy()), ('identity', frame.HasIdentity.to_numpy()),
                              ('week', day_index//7+1)]:
            for key in np.unique(values):
                keep = values == key
                if np.unique(y[keep]).size == 2:
                    group_rows.append(dict(model=name, group=group, level=key, n=int(keep.sum()),
                                           fraud=int(y[keep].sum()), rate=y[keep].mean(), **scores(y[keep], pred[keep])))
    reference = selection['winner']['model']
    contrasts = [(reference, 'logistic'), ('lgbm_full_63', 'lgbm_core_63'), ('lgbm_full_63', 'xgb_full'),
                 ('refit', reference)]
    deltas = []
    full_ap = {row['model']:row['ap'] for row in rows}
    for lead, baseline in contrasts:
        lower, upper = interval(replicates[lead] - replicates[baseline])
        deltas.append(dict(model=lead, comparison=baseline, ap_delta=full_ap[lead]-full_ap[baseline],
                           delta_lo=lower, delta_hi=upper, block_days=7))
    write_csv(rows, out / 'model_metrics.csv')
    write_csv(curve, out / 'pr_curves.csv')
    write_csv(group_rows, out / 'model_segments.csv')
    write_csv(deltas, out / 'model_ap_deltas.csv')


def top_indices(score, day_indices, budget, ids, allow_idle=False):
    selected = []
    for index in day_indices:
        target = int(np.floor(len(index)*budget)) if budget < 1 else min(len(index), int(budget))
        order = np.lexsort((ids[index], -score[index]))
        chosen = index[order[:target]]
        selected.append(chosen[score[chosen] > 0] if allow_idle else chosen)
    return np.concatenate(selected)


def realized(y, amount, value, rho, review, friction):
    return y*(value+rho*amount) - review - (1-y)*friction


def policy_stats(index, y, amount, utility):
    hits = y[index] == 1
    fraud = int(hits.sum())
    fraud_amount = float(amount[index][hits].sum())
    review = len(index)
    return dict(review=review, review_share=review/len(y), tp=fraud, fp=review-fraud,
                precision=fraud/review if review else 0., recall=fraud/y.sum(),
                fraud_amount=fraud_amount, amount_capture=fraud_amount/np.dot(y, amount),
                net_proxy=float(utility[index].sum()))


def decision(frame, probability, out):
    y = frame.isFraud.to_numpy()
    ids = frame.TransactionID.to_numpy()
    amount = frame.TransactionAmt.to_numpy()
    days = frame.TransactionDT.to_numpy()//86400
    day_indices = [np.flatnonzero(days == day) for day in np.unique(days)]
    utility = realized(y, amount, CASE_VALUE, RECOVERY, REVIEW_COST, FRICTION)
    value_score = probability*(CASE_VALUE+RECOVERY*amount) - REVIEW_COST - (1-probability)*FRICTION
    ranking = dict(amount=amount, risk=probability, risk_times_amount=probability*amount, net_value=value_score)
    rows, selections, daily_rows, mix_rows = [], {}, [], []
    for budget in (*BUDGETS, 50):
        for policy, score in ranking.items():
            selected = top_indices(score, day_indices, budget, ids)
            rows.append(dict(budget_type='fraction' if budget < 1 else 'fixed_per_day', budget=budget,
                             policy=policy, **policy_stats(selected, y, amount, utility)))
            if budget == FOCUS:
                selections[policy] = selected
                at_day = dict(zip(*np.unique(days[selected], return_counts=True)))
                tp = dict(zip(*np.unique(days[selected[y[selected] == 1]], return_counts=True)))
                for day, batch in zip(np.unique(days), day_indices):
                    subset = selected[days[selected] == day]
                    daily_rows.append(dict(policy=policy, relative_day=day, total=len(batch),
                                           total_fraud=int(y[batch].sum()), review=at_day.get(day, 0),
                                           tp=tp.get(day, 0), fraud_amount=float(np.dot(y[subset], amount[subset])),
                                           net_proxy=float(utility[subset].sum())))
                product = frame.ProductCD.to_numpy()
                for group in np.unique(product):
                    mask = product == group
                    mix_rows.append(dict(policy=policy, product=group, total=int(mask.sum()),
                                         total_fraud=int(y[mask].sum()), total_fraud_amount=float(np.dot(y[mask], amount[mask])),
                                         **policy_stats(selected[mask[selected]], y, amount, utility)))
    for budget in (.03, .10):
        idx = top_indices(value_score, day_indices, budget, ids, allow_idle=True)
        rows.append(dict(budget_type='fraction_cap', budget=budget, policy='net_positive',
                         **policy_stats(idx, y, amount, utility)))
    grid = []
    for value in (0., 15., 30., 60., 120.):
        for rho in (0., .10, .30, .60, 1.):
            for friction in (0., 5., 15.):
                actual = realized(y, amount, value, rho, REVIEW_COST, friction)
                option_score = probability*(value+rho*amount) - REVIEW_COST - (1-probability)*friction
                choice = top_indices(option_score, day_indices, FOCUS, ids)
                option = policy_stats(choice, y, amount, actual)
                against_risk = actual[selections['risk']].sum()
                against_amount = actual[selections['amount']].sum()
                grid.append(dict(case_value=value, rho=rho, friction=friction, review_cost=REVIEW_COST,
                                 **option, delta_vs_risk=option['net_proxy']-against_risk,
                                 delta_vs_amount=option['net_proxy']-against_amount))
    differences = []
    for length in (3, 7, 14):
        day_index, weights = block_weights(days, length=length)
        aggregates = {}
        for policy, index in selections.items():
            aggregates[policy] = {}
            for name, measure in [('net_proxy', utility), ('fraud_amount', y*amount), ('tp', y)]:
                aggregates[policy][name] = np.bincount(day_index[index], weights=measure[index], minlength=weights.shape[1])
        for lead, baseline in [('net_value', 'risk'), ('net_value', 'amount'), ('risk', 'amount')]:
            for measure in ['net_proxy', 'fraud_amount', 'tp']:
                delta = aggregates[lead][measure]-aggregates[baseline][measure]
                lower, upper = interval(weights @ delta)
                differences.append(dict(policy=lead, comparison=baseline, metric=measure, delta=delta.sum(),
                                        lo=lower, hi=upper, block_days=length))
    write_csv(rows, out / 'decision_frontier.csv')
    write_csv(daily_rows, out / 'decision_daily.csv')
    write_csv(mix_rows, out / 'decision_product_mix.csv')
    write_csv(grid, out / 'decision_scenarios.csv')
    write_csv(differences, out / 'decision_deltas.csv')


def profile(frame, bounds, source, out):
    windows = []
    for name, start, stop in zip(WINDOWS, bounds, bounds[1:]):
        target = frame.iloc[start:stop]
        fraud = target.isFraud == 1
        windows.append(dict(window=name, n=len(target), fraud=int(fraud.sum()), rate=fraud.mean(),
                            t_first=int(target.TransactionDT.iloc[0]), t_last=int(target.TransactionDT.iloc[-1]),
                            first_day=int(target.TransactionDT.iloc[0]//86400), last_day=int(target.TransactionDT.iloc[-1]//86400),
                            observed_relative_days=int((target.TransactionDT//86400).nunique()),
                            identity_n=int(target.HasIdentity.sum()), fraud_amount=float(target.loc[fraud, 'TransactionAmt'].sum())))
    raw = HERE.parent / 'ieee-fraud-detection.zip'
    with raw.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    with zipfile.ZipFile(raw) as archive:
        checksums = {item.filename:f'{item.CRC:08x}' for item in archive.infolist()}
    if digest != '4cc646da09d0a9b265983ffed775b1f9ee15af5266586df610e04d6adae0b829':
        raise ValueError('ZIP does not match previous-stage data provenance')
    reference = pq.read_table(source.with_name('model_train.parquet'), columns=['TransactionID', 'DataSplit']).to_pandas()
    expected = np.where(np.arange(len(frame)) < bounds[3], 'fit', 'validation')
    if not np.array_equal(reference.TransactionID, frame.TransactionID) or not np.array_equal(reference.DataSplit, expected):
        raise ValueError('Failed to reconcile timestamp cut with report 2 model table')
    test = pq.read_table(source.with_name('analysis_test.parquet'), columns=['TransactionDT', 'HasIdentity', 'ProductCD']).to_pandas()
    products = []
    for window, target in [('fit_full_80', frame.iloc[:bounds[3]]), ('holdout', frame.iloc[bounds[3]:]), ('competition_test', test)]:
        for key, part in target.groupby('ProductCD'):
            products.append(dict(window=window, product=key, n=len(part), share=len(part)/len(target),
                                 identity_rate=part.HasIdentity.mean(), fraud_rate=part.isFraud.mean() if 'isFraud' in part else None))
    write_csv(windows, out / 'time_windows.csv')
    write_csv(products, out / 'input_product_drift.csv')
    return dict(zip_sha256=digest, zip_crc32=checksums, time_bounds=bounds,
                official_test=dict(n=len(test), first=int(test.TransactionDT.min()), last=int(test.TransactionDT.max()),
                                   identity_n=int(test.HasIdentity.sum())),
                versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                              sklearn=sklearn.__version__), seed=SEED,
                decision_base=dict(case_value=CASE_VALUE, recovery_fraction=RECOVERY, review_cost=REVIEW_COST,
                                   friction=FRICTION, review_share=FOCUS))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=HERE / 'evidence')
    args = parser.parse_args()
    work, out = args.work, args.out
    out.mkdir(parents=True, exist_ok=True)
    frame, bounds, source = load_source(SOURCE_COLS)
    digest = profile(frame, bounds, source, out)
    selection = json.loads((work / 'selection.json').read_text(encoding='utf-8'))
    digest.update(selection)
    calibration, holdout = frame.iloc[bounds[2]:], frame.iloc[bounds[3]:]
    cal_size = bounds[3]-bounds[2]
    refit = np.load(work / 'refit.npy')
    probabilities, params = calibrated(refit, calibration.isFraud.to_numpy(), cal_size)
    digest['platt'] = params
    y = holdout.isFraud.to_numpy()
    calibration_tables(probabilities, calibration.isFraud.to_numpy(), cal_size, out)
    write_daily_calibration(holdout.TransactionDT.to_numpy() // 86400, y,
                            probabilities['raw'][cal_size:], probabilities['platt'][cal_size:], out)
    models = {row['model']: np.load(work / (row['model'] + '.npy'))[cal_size:] for row in selection['candidates']}
    models['refit'] = refit[cal_size:]
    estimate_models(models, y, holdout, selection, out)
    decision(holdout, probabilities['platt'][cal_size:], out)
    write_csv(pd.read_csv(work / 'refit_gain.csv'), out / 'model_fit_gain.csv')
    (out / 'run_summary.json').write_text(json.dumps(digest, indent=2), encoding='utf-8')
    print('FINAL MODEL AND DECISION EVIDENCE', digest['winner'], flush=True)
    print(pd.read_csv(out / 'model_metrics.csv').to_string(index=False))
    exact = pd.read_csv(out / 'decision_frontier.csv').query('budget == 0.03 and budget_type == "fraction"')
    print(exact.to_string(index=False))


if __name__ == '__main__':
    main()
