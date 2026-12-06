import argparse
import gc
import json
import os
from pathlib import Path

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(variable, '6')

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
SEED = 20261205
META = {'TransactionID', 'TransactionDT', 'isFraud', 'ElapsedDay', 'LogTransactionAmt'}
CORE_NUM = ['TransactionAmt', 'HasIdentity', 'dist1', 'dist2'] + [
    f'{prefix}{index}' for prefix, count in (('C', 14), ('D', 15)) for index in range(1, count + 1)
]
CORE_CAT = ['ProductCD', 'card4', 'card6', 'P_emaildomain', 'R_emaildomain', 'DeviceType'] + [
    f'M{index}' for index in range(1, 10)
]


def load_source(columns=None):
    paths = list(HERE.parent.glob('*/*/*/data/analysis_train.parquet'))
    if len(paths) != 1:
        raise ValueError(f'Expected one canonical analysis_train.parquet; found {paths}')
    source = paths[0]
    frame = pq.read_table(source, columns=columns).to_pandas()
    if not frame.TransactionDT.is_monotonic_increasing or not frame.TransactionID.is_unique:
        raise ValueError('Expected unique transaction keys in chronological order')
    if len(frame) != 590540 or int(frame.isFraud.sum()) != 20663:
        raise ValueError('Input did not match the previous-stage labeled artifact')
    time = frame.TransactionDT.to_numpy()
    bounds = [0] + [int(np.searchsorted(time, time[int(len(time) * quantile)])) for quantile in (.64, .72)]
    bounds.extend((int(np.searchsorted(time, 12192900)), len(frame)))
    return frame, bounds, source


def write_csv(records, path):
    pd.DataFrame(records).to_csv(path, index=False, encoding='utf-8-sig')


def inputs(frame, fit_stop, variant):
    names = [name for name in frame if name not in META and (variant != 'core' or (
        not name.startswith('V') and not name.startswith('id_') and name != 'DeviceInfo'
    ))]
    values = np.empty((len(frame), len(names)), dtype=np.float32)
    category_ids = []
    for position, name in enumerate(names):
        series = frame[name]
        if not pd.api.types.is_numeric_dtype(series.dtype):
            history = series.iloc[:fit_stop].dropna()
            if variant == 'frequency':
                mapping = history.value_counts() / fit_stop
            else:
                mapping = {category: code for code, category in enumerate(pd.unique(history))}
                category_ids.append(position)
            values[:, position] = series.map(mapping).to_numpy(dtype=np.float32, na_value=np.nan)
        else:
            values[:, position] = series.to_numpy(dtype=np.float32, na_value=np.nan)
    return values, names, category_ids


def compress_log(values):
    return np.sign(values) * np.log1p(np.abs(values))


def logit(frame, fit_stop):
    model = make_pipeline(ColumnTransformer([
        ('number', make_pipeline(FunctionTransformer(compress_log), SimpleImputer(
            strategy='median', add_indicator=True), StandardScaler()), CORE_NUM),
        ('category', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=100), CORE_CAT),
    ]), LogisticRegression(solver='liblinear', C=.5, max_iter=150, random_state=SEED))
    return model.fit(frame.iloc[:fit_stop], frame.isFraud.iloc[:fit_stop]).predict_proba(frame.iloc[fit_stop:])[:, 1]


def lightgbm_fit(values, names, categories, labels, fit_stop, dev_stop, leaves, rounds=None):
    import lightgbm as lgb

    train = lgb.Dataset(values[:fit_stop], label=labels[:fit_stop], feature_name=names, categorical_feature=categories)
    params = dict(objective='binary', metric='average_precision', learning_rate=.045,
                  num_leaves=leaves, min_data_in_leaf=65, feature_fraction=.8, bagging_fraction=.85,
                  bagging_freq=1, lambda_l2=2., min_data_per_group=80, cat_smooth=15,
                  force_col_wise=True, deterministic=True, seed=SEED, num_threads=6, verbosity=-1,
                  max_bin=127)
    if rounds is None:
        dev = train.create_valid(values[fit_stop:dev_stop], label=labels[fit_stop:dev_stop])
        model = lgb.train(params, train, num_boost_round=750, valid_sets=[dev], callbacks=[
            lgb.early_stopping(70, verbose=False), lgb.log_evaluation(100)
        ])
        rounds = model.best_iteration
    else:
        model = lgb.train(params, train, num_boost_round=rounds)
    return model.predict(values[fit_stop:], num_threads=6), rounds, model


def xgboost_fit(values, names, labels, fit_stop, dev_stop, rounds=None):
    import xgboost as xgb

    train = xgb.QuantileDMatrix(values[:fit_stop], label=labels[:fit_stop], feature_names=names, max_bin=127, nthread=5)
    params = dict(objective='binary:logistic', disable_default_eval_metric=1,
                  tree_method='hist', max_depth=7, eta=.07, min_child_weight=10,
                  subsample=.85, colsample_bytree=.8, reg_lambda=3., max_bin=127, nthread=5, seed=SEED)
    if rounds is None:
        dev = xgb.QuantileDMatrix(values[fit_stop:dev_stop], label=labels[fit_stop:dev_stop],
                                 ref=train, max_bin=127, nthread=5, feature_names=names)
        model = xgb.train(params, train, num_boost_round=550, evals=[(dev, 'dev')], maximize=True,
                          early_stopping_rounds=65, verbose_eval=100, custom_metric=lambda pred, data: (
                              'AP', average_precision_score(data.get_label(), pred)))
        rounds = model.best_iteration + 1
    else:
        model = xgb.train(params, train, num_boost_round=rounds)
    return model.inplace_predict(values[fit_stop:], iteration_range=(0, rounds)), rounds, model


def scores(labels, pred):
    return dict(ap=average_precision_score(labels, pred), roc_auc=roc_auc_score(labels, pred))


def save_candidate(name, pred, rounds, labels, bounds, work):
    fit_stop, dev_stop = bounds[1:3]
    report = {'model': name, 'rounds': rounds, **scores(labels[fit_stop:dev_stop], pred[:dev_stop-fit_stop])}
    np.save(work / f'{name}.npy', pred[dev_stop-fit_stop:])
    (work / f'{name}.json').write_text(json.dumps(report), encoding='utf-8')
    print('DEVELOPMENT', report, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('lgbm', 'xgb', 'final'))
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    frame, bounds, _ = load_source()
    _, fit_stop, dev_stop, cal_stop, _ = bounds
    labels = frame.isFraud.to_numpy()
    print('TIME BOUNDS', bounds, flush=True)
    if args.stage == 'lgbm':
        save_candidate('amount', frame.TransactionAmt.to_numpy()[fit_stop:], None, labels, bounds, work)
        save_candidate('logistic', logit(frame, fit_stop), None, labels, bounds, work)
        for variant, leaves_options in [('core', [63]), ('full', [63, 127])]:
            values, names, cats = inputs(frame, fit_stop, variant)
            for leaves in leaves_options:
                print('FIT LightGBM', variant, leaves, len(names), flush=True)
                pred, rounds, model = lightgbm_fit(values, names, cats, labels, fit_stop, dev_stop, leaves)
                save_candidate(f'lgbm_{variant}_{leaves}', pred, rounds, labels, bounds, work)
                del model
            del values
            gc.collect()
    elif args.stage == 'xgb':
        print('FIT XGBoost full', flush=True)
        values, names, _ = inputs(frame, fit_stop, 'frequency')
        pred, rounds, _ = xgboost_fit(values, names, labels, fit_stop, dev_stop)
        save_candidate('xgb_full', pred, rounds, labels, bounds, work)
    else:
        names = ['amount', 'logistic', 'lgbm_core_63', 'lgbm_full_63', 'lgbm_full_127', 'xgb_full']
        records = [json.loads((work / f'{name}.json').read_text(encoding='utf-8')) for name in names]
        winner = max(records, key=lambda row: row['ap'])
        print('LOCKED WINNER', winner, flush=True)
        rounds = winner['rounds']
        if winner['model'].startswith('lgbm'):
            _, variant, leaves = winner['model'].split('_')
            values, fields, cats = inputs(frame, dev_stop, variant)
            pred, _, model = lightgbm_fit(values, fields, cats, labels, dev_stop, cal_stop, int(leaves), rounds)
            gain = model.feature_importance(importance_type='gain')
        elif winner['model'] == 'xgb_full':
            values, fields, _ = inputs(frame, dev_stop, 'frequency')
            pred, _, model = xgboost_fit(values, fields, labels, dev_stop, cal_stop, rounds)
            importance = model.get_score(importance_type='total_gain')
            gain = [importance.get(name, 0) for name in fields]
        else:
            raise ValueError('Expected a boosting model to win; review development scores')
        np.save(work / 'refit.npy', pred)
        write_csv(pd.DataFrame({'field': fields, 'training_gain': gain}).sort_values('training_gain', ascending=False),
                  work / 'refit_gain.csv')
        (work / 'selection.json').write_text(json.dumps({'winner': winner, 'candidates': records}), encoding='utf-8')
        print('REFIT COMPLETE', len(pred), flush=True)


if __name__ == '__main__':
    main()
