"""Build auditable analysis tables and time-split model features from the Kaggle ZIP."""

import argparse
import hashlib
import json
import platform
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


KEY = "TransactionID"
LABEL = "isFraud"
TIME = "TransactionDT"
AMOUNT = "TransactionAmt"
DAY = "ElapsedDay"
LOG_AMOUNT = "LogTransactionAmt"
IDENTITY = "HasIdentity"
PARTITION = "DataSplit"
BATCH_SIZE = 20_000
HIGH_MISSING = 0.95
FIT_FRACTION = 0.80
TRANSACTION_CATEGORIES = {
    "ProductCD", "addr1", "addr2", "P_emaildomain", "R_emaildomain",
    *(f"card{i}" for i in range(1, 7)),
    *(f"M{i}" for i in range(1, 10)),
}
IDENTITY_CATEGORIES = {"DeviceType", "DeviceInfo", *(f"id_{i}" for i in range(12, 39))}
CATEGORIES = TRANSACTION_CATEGORIES | IDENTITY_CATEGORIES


def normalize(column):
    return re.sub(r"^id-(\d+)$", r"id_\1", column)


def csv_dtypes(columns, name):
    dtypes = {
        column: "string[pyarrow]" if normalize(column) in CATEGORIES else "float64"
        for column in columns
    }
    label_type = "float64" if name == "sample_submission.csv" else "int8"
    for column, dtype in {KEY: "int64", TIME: "int64", LABEL: label_type}.items():
        if column in dtypes:
            dtypes[column] = dtype
    return dtypes


def read_batches(archive, name):
    options = {"keep_default_na": False, "na_values": [""], "encoding": "utf-8"}
    with archive.open(name) as source:
        columns = pd.read_csv(source, nrows=0, **options).columns
    with archive.open(name) as source:
        yield from pd.read_csv(
            source, dtype=csv_dtypes(columns, name), chunksize=BATCH_SIZE, **options
        )


def check(condition, message):
    if not condition:
        raise ValueError(message)


def normalize_batch(batch, changes):
    batch = batch.rename(columns=normalize)
    check(batch.columns.is_unique, "Column names collide after identity normalization")
    for col in batch.columns.intersection(CATEGORIES):
        values = batch[col]
        trimmed = values.str.strip()
        changes[col] += int(values.ne(trimmed).sum())
        batch[col] = trimmed.mask(trimmed.eq(""))
    numeric = batch.select_dtypes(include="number")
    check(not np.isinf(numeric.to_numpy()).any(), "Source contains an infinite number")
    return batch


def missing_by_column(batch):
    return {str(col): int(value) for col, value in batch.isna().sum().items()}


def manifest_row(info, rows, cols, uniqueness):
    return {
        "file": info.filename, "rows": int(rows), "columns": int(cols),
        "bytes": info.file_size, "crc32": f"{info.CRC:08x}",
        "unique_transaction_ids": int(uniqueness),
        "duplicate_transaction_ids": int(rows - uniqueness),
    }


def analysis_schema(columns):
    types = {
        KEY: pa.int64(), LABEL: pa.int8(), TIME: pa.int64(),
        DAY: pa.int32(), IDENTITY: pa.uint8(),
    }
    return pa.schema([
        (col, types.get(col, pa.string() if col in CATEGORIES else pa.float64()))
        for col in columns
    ])


def integrate(archive, split, data_dir):
    identity_name = f"{split}_identity.csv"
    transaction_name = f"{split}_transaction.csv"
    raw_identity_nulls, raw_transaction_nulls = Counter(), Counter()
    changes, integrated_nulls = Counter(), Counter()
    examples = {}
    identity_batches = []
    for number, batch in enumerate(read_batches(archive, identity_name)):
        raw_identity_nulls.update(missing_by_column(batch))
        if number == 0 and split == "train":
            columns = [KEY, "id_01", "id_02", "id_12", "DeviceType", "DeviceInfo"]
            examples[identity_name] = batch.loc[:5, columns].to_json(orient="records")
        identity_batches.append(normalize_batch(batch, changes))
    identity = pd.concat(identity_batches, ignore_index=True)
    del identity_batches
    check(identity[KEY].is_unique, f"{identity_name}: duplicate {KEY}")
    identity[IDENTITY] = np.uint8(1)
    identity = identity.set_index(KEY)
    identity_ids = identity.index.to_numpy()
    identity_columns = [col for col in identity.columns if col != IDENTITY]

    all_ids = []
    labels = Counter()
    joins = Counter()
    writer = None
    row_count = 0
    try:
        for number, batch in enumerate(read_batches(archive, transaction_name)):
            raw_transaction_nulls.update(missing_by_column(batch))
            if number == 0 and split == "train":
                columns = [KEY, LABEL, TIME, AMOUNT, "ProductCD", "card4", "P_emaildomain"]
                examples[transaction_name] = batch.loc[:5, columns].to_json(orient="records")
            batch = normalize_batch(batch, changes)
            check(batch[KEY].is_unique, f"{transaction_name}: duplicate {KEY} within batch")
            check(batch[TIME].ge(0).all(), f"{transaction_name}: invalid {TIME}")
            check(batch[AMOUNT].notna().all() and batch[AMOUNT].ge(0).all(),
                  f"{transaction_name}: missing or negative {AMOUNT}")
            if split == "train":
                check(batch[LABEL].isin([0, 1]).all(), "Invalid training label")
                labels.update(batch[LABEL].value_counts().to_dict())
            all_ids.append(batch[KEY].to_numpy(copy=True))

            joined = batch.join(identity, on=KEY, how="left", validate="one_to_one")
            check(len(joined) == len(batch) and joined[KEY].equals(batch[KEY]),
                  f"{split}: join changed transaction rows or order")
            if split == "train":
                check(joined[LABEL].equals(batch[LABEL]), "Join changed training labels")
            matched = joined[IDENTITY].fillna(0).astype("uint8")
            joins.update(matched.value_counts().to_dict())
            derived = pd.DataFrame({
                IDENTITY: matched,
                DAY: (joined[TIME] // 86_400).astype("int32"),
                LOG_AMOUNT: np.log1p(joined[AMOUNT]),
            })
            joined = pd.concat([joined.drop(columns=IDENTITY), derived], axis=1)
            integrated_nulls.update(missing_by_column(joined))
            row_count += len(joined)
            if writer is None:
                schema = analysis_schema(joined.columns)
                writer = pq.ParquetWriter(data_dir / f"analysis_{split}.parquet", schema)
            writer.write_table(pa.Table.from_pandas(joined, schema=schema, preserve_index=False))
    finally:
        if writer is not None:
            writer.close()

    transaction_ids = np.concatenate(all_ids)
    check(len(np.unique(transaction_ids)) == row_count,
          f"{transaction_name}: duplicate {KEY} across batches")
    matched_ids = np.intersect1d(transaction_ids, identity_ids, assume_unique=True)
    check(len(matched_ids) == joins[1], f"{split}: independently counted join mismatch")
    tx_info, id_info = archive.getinfo(transaction_name), archive.getinfo(identity_name)
    files = [
        manifest_row(tx_info, row_count, len(raw_transaction_nulls), row_count),
        manifest_row(id_info, len(identity), len(raw_identity_nulls), len(identity)),
    ]
    raw_nulls = {transaction_name: raw_transaction_nulls, identity_name: raw_identity_nulls}
    summary = {
        "rows": row_count, "analysis_columns": len(integrated_nulls), "matched": joins[1],
        "unmatched": joins[0], "match_rate": joins[1] / row_count,
        "identity_only_ids": len(identity) - len(matched_ids),
        "labels": {str(k): int(v) for k, v in sorted(labels.items())},
        "trimmed_category_cells": int(sum(changes.values())),
        "raw_null_cells": int(sum(raw_transaction_nulls.values()) + sum(raw_identity_nulls.values())),
        "joined_null_cells": int(sum(integrated_nulls.values())),
        "identity_columns": identity_columns,
    }
    print(f"{split}: {row_count:,} transactions, {joins[1]:,} identity matches "
          f"({summary['match_rate']:.2%}), {len(integrated_nulls)} analysis columns", flush=True)
    return summary, files, raw_nulls, integrated_nulls, transaction_ids, examples


def sample_submission(archive, test_ids):
    name = "sample_submission.csv"
    frames = list(read_batches(archive, name))
    sample = pd.concat(frames, ignore_index=True)
    check(np.array_equal(sample[KEY].to_numpy(), test_ids),
          "Submission example IDs do not match test transactions in order")
    check(sample[LABEL].between(0, 1).all(), "Submission example contains invalid scores")
    info = archive.getinfo(name)
    return manifest_row(info, len(sample), len(sample.columns), sample[KEY].nunique()), {
        str(k): int(v) for k, v in sample[LABEL].value_counts().items()
    }


def amount_profile(values):
    q1, median, q3, p99 = np.quantile(values, [0.25, 0.5, 0.75, 0.99])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return {
        "min": float(values.min()), "max": float(values.max()),
        "mean": float(values.mean()), "q1": float(q1), "median": float(median),
        "q3": float(q3), "p99": float(p99), "iqr_lower": float(lower),
        "iqr_upper": float(upper), "above_iqr_upper": int((values > upper).sum()),
        "below_iqr_lower": int((values < lower).sum()),
    }


def partition_summary(base, mask):
    rows = base.loc[mask]
    return {
        "rows": len(rows), "fraud": int(rows[LABEL].sum()),
        "fraud_rate": float(rows[LABEL].mean()), "time_min": int(rows[TIME].min()),
        "time_max": int(rows[TIME].max()),
    }


def fit_transforms(data_dir):
    train_path = data_dir / "analysis_train.parquet"
    base = pd.read_parquet(train_path, columns=[KEY, LABEL, TIME, AMOUNT, IDENTITY])
    test_base = pd.read_parquet(data_dir / "analysis_test.parquet", columns=[TIME, AMOUNT])
    times = base[TIME].to_numpy()
    cutoff_rank = int(len(times) * FIT_FRACTION)
    cutoff = int(np.partition(times, cutoff_rank)[cutoff_rank])
    use_fit = times < cutoff
    check(use_fit.any() and not use_fit.all(), "Chronological split yielded an empty partition")
    partitions = {
        "cutoff_seconds": cutoff, "target_fit_fraction": FIT_FRACTION,
        "fit": partition_summary(base, use_fit),
        "validation": partition_summary(base, ~use_fit),
        "test": {"rows": len(test_base), "time_min": int(test_base[TIME].min()),
                 "time_max": int(test_base[TIME].max())},
    }
    profiles = {
        "train": amount_profile(base[AMOUNT].to_numpy()),
        "test": amount_profile(test_base[AMOUNT].to_numpy()),
    }
    profiles["train"]["fraud_rate"] = float(base[LABEL].mean())
    profiles["train"]["matched_fraud"] = int(base.loc[base[IDENTITY].eq(1), LABEL].sum())
    profiles["train"]["unmatched_fraud"] = int(base.loc[base[IDENTITY].eq(0), LABEL].sum())
    models = {}
    columns = pq.ParquetFile(train_path).schema_arrow.names
    metadata = {KEY, LABEL}
    raw_time_and_amount = {TIME, DAY, AMOUNT}
    for start in range(0, len(columns), 16):
        group = columns[start:start + 16]
        fit_rows = pd.read_parquet(train_path, columns=group).loc[use_fit]
        for column in group:
            values = fit_rows[column]
            missing = float(values.isna().mean())
            rule = {"fit_missing_rate": missing}
            if column in metadata:
                rule["action"] = "metadata"
            elif column in raw_time_and_amount:
                rule["action"] = "analysis_only"
            elif column == IDENTITY:
                rule["action"] = "binary"
            elif missing >= HIGH_MISSING:
                rule["action"] = "drop_high_missing"
            elif values.nunique(dropna=True) < 2:
                rule["action"] = "drop_constant"
            elif column == LOG_AMOUNT:
                rule.update(action="standardize", mean=float(values.mean()), std=float(values.std(ddof=0)))
            elif column in CATEGORIES:
                frequencies = values.value_counts(normalize=False, dropna=True)
                rule.update(action="frequency", missing_frequency=missing,
                            frequencies={str(k): int(v) / len(values) for k, v in frequencies.items()})
            else:
                rule.update(action="median", median=float(values.median()))
            models[column] = rule
    return models, partitions, profiles


def model_name(column, action):
    if action == "frequency":
        return f"{column}_freq"
    if action == "standardize":
        return f"{column}_z"
    return column


def export_features(data_dir, split, rules, cutoff):
    source = pq.ParquetFile(data_dir / f"analysis_{split}.parquet")
    features = [col for col, rule in rules.items() if rule["action"] in {
        "binary", "standardize", "frequency", "median",
    }]
    metadata = [KEY, LABEL] if split == "train" else [KEY]
    schema = pa.schema(
        [(col, pa.int64() if col == KEY else pa.int8()) for col in metadata]
        + [(PARTITION, pa.string())]
        + [(model_name(col, rules[col]["action"]),
            pa.uint8() if col == IDENTITY else pa.float32()) for col in features]
    )
    imputed = Counter()
    unseen = Counter()
    n_rows = 0
    with pq.ParquetWriter(data_dir / f"model_{split}.parquet", schema) as writer:
        for raw in source.iter_batches(batch_size=BATCH_SIZE, columns=metadata + [TIME] + features):
            frame = raw.to_pandas()
            output = {col: frame[col] for col in metadata}
            output[PARTITION] = np.where(frame[TIME].to_numpy() < cutoff, "fit", "validation") \
                if split == "train" else np.repeat("test", len(frame))
            for column in features:
                rule = rules[column]
                action = rule["action"]
                values = frame[column]
                if action == "frequency":
                    mapped = values.map(rule["frequencies"])
                    absent = values.isna()
                    imputed[column] += int(absent.sum())
                    unseen[column] += int((mapped.isna() & ~absent).sum())
                    values = mapped.mask(absent, rule["missing_frequency"]).fillna(0.0)
                elif action == "median":
                    imputed[column] += int(values.isna().sum())
                    values = values.fillna(rule["median"])
                elif action == "standardize":
                    values = (values - rule["mean"]) / rule["std"]
                output[model_name(column, action)] = values
            processed = pd.DataFrame(output)
            check(np.isfinite(processed[[
                model_name(col, rules[col]["action"]) for col in features
            ]].to_numpy()).all(), f"{split}: model output contains missing or nonfinite features")
            check(processed[KEY].equals(frame[KEY]), "Key order changed during transformation")
            writer.write_table(pa.Table.from_pandas(processed, schema=schema, preserve_index=False))
            n_rows += len(frame)
    print(f"{split}: {n_rows:,} model rows, {len(features)} features", flush=True)
    return {
        "rows": n_rows, "columns": len(schema), "features": len(features),
        "numeric_filled": int(sum(imputed[col] for col in features if rules[col]["action"] == "median")),
        "categorical_missing_mapped": int(sum(imputed[col] for col in features if rules[col]["action"] == "frequency")),
        "unseen_categories_mapped": int(sum(unseen.values())),
    }, imputed, unseen


def field_role(column):
    if column == KEY:
        return "交易主键"
    if column == LABEL:
        return "二元标签，1 为欺诈，0 为非欺诈"
    if column == TIME:
        return "距未知参考时点的秒数"
    if column == AMOUNT:
        return "原始交易金额，单位 USD"
    if column == DAY:
        return "相对日编号，交易相对秒数整除 86400"
    if column == LOG_AMOUNT:
        return "交易金额的自然对数变换 ln(1+x)"
    if column == IDENTITY:
        return "身份记录匹配标记，1 为匹配，0 为未匹配"
    if column in {"DeviceInfo", "DeviceType"}:
        return "设备描述或设备类型"
    if column == "ProductCD":
        return "产品类别代码"
    if column in {"P_emaildomain", "R_emaildomain"}:
        return "买方邮箱域名（P）或收方邮箱域名（R）"
    if re.fullmatch(r"card[1-6]", column):
        return "匿名支付卡类别字段"
    if column in {"addr1", "addr2"}:
        return "匿名账单地区或国家代码"
    if column in {"dist1", "dist2"}:
        return "距离相关数值，沿用源字段"
    if re.fullmatch(r"C\d+", column):
        return "计数类数值，具体含义匿名"
    if re.fullmatch(r"D\d+", column):
        return "时间间隔类数值"
    if re.fullmatch(r"V\d+", column):
        return "Vesta 衍生数值，具体含义匿名"
    if re.fullmatch(r"M\d+", column):
        return "匹配类类别字段"
    if column in TRANSACTION_CATEGORIES:
        return "Kaggle 标记的交易类别字段"
    if column in IDENTITY_CATEGORIES:
        return "Kaggle 标记的匿名身份类别字段"
    return "匿名数值字段，沿用源字段名称"


def write_csv(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def dump_json(payload, path):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_audit(evidence, runs, files, output, rules, model_runs, stats):
    write_csv(files, evidence / "原始文件清单.csv")
    raw_records = []
    for _, _, raw, _, _, _ in runs.values():
        for file, counts in raw.items():
            rows = next(item["rows"] for item in files if item["file"] == file)
            raw_records.extend({"file": file, "field": col, "missing": n, "missing_rate": n / rows}
                               for col, n in counts.items())
    write_csv(raw_records, evidence / "原始字段缺失.csv")

    train_counts, test_counts = (runs[split][3] for split in ("train", "test"))
    train_rows, test_rows = (runs[split][0]["rows"] for split in ("train", "test"))
    train_identity_names = set(runs["train"][0]["identity_columns"])
    dictionary = []
    for col, rule in rules.items():
        action = rule["action"]
        dictionary.append({
            "analysis_field": col, "role": field_role(col),
            "source": "derived" if col in {DAY, LOG_AMOUNT, IDENTITY}
            else ("identity" if col in train_identity_names else "transaction"),
            "analysis_dtype": str(analysis_schema([col]).field(0).type),
            "train_missing": train_counts[col], "train_missing_rate": train_counts[col] / train_rows,
            "test_missing": test_counts[col] if col in test_counts else None,
            "test_missing_rate": test_counts[col] / test_rows if col in test_counts else None,
            "fit_missing_rate": rule["fit_missing_rate"], "model_rule": action,
            "model_field": model_name(col, action) if action not in {
                "analysis_only", "drop_high_missing", "drop_constant",
            } else "",
            "train_imputed_or_missing_mapped": model_runs["train"][1].get(col),
            "test_imputed_or_missing_mapped": model_runs["test"][1].get(col),
            "train_unseen_mapped": model_runs["train"][2].get(col),
            "test_unseen_mapped": model_runs["test"][2].get(col),
        })
    dictionary.append({
        "role": "建模分区标记，取 fit、validation 或 test",
        "source": "derived", "model_rule": "metadata", "model_field": PARTITION,
    })
    write_csv(dictionary, evidence / "字段字典与处理决策.csv")
    dump_json(stats, evidence / "运行指标.json")
    dump_json(rules, output / "model_transforms.json")
    dump_json({name: json.loads(records) for name, records in runs["train"][5].items()},
              evidence / "原始样例.json")


def run(source, root):
    data, evidence = root / "data", root / "evidence"
    data.mkdir()
    evidence.mkdir()
    with source.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    print(f"Source: {source.name} | {source.stat().st_size:,} bytes | SHA-256 {digest}", flush=True)
    with ZipFile(source) as archive:
        runs = {split: integrate(archive, split, data) for split in ("train", "test")}
        train_ids, test_ids = (runs[split][4] for split in ("train", "test"))
        check(not np.intersect1d(train_ids, test_ids, assume_unique=True).size, "Train/test IDs overlap")
        sample, placeholder_values = sample_submission(archive, test_ids)
        files = runs["train"][1] + runs["test"][1] + [sample]
    train_schema, test_schema = (
        pq.ParquetFile(data / f"analysis_{split}.parquet").schema_arrow for split in ("train", "test")
    )
    check(train_schema.remove(train_schema.get_field_index(LABEL)) == test_schema,
          "Train/test analytical schemas differ beyond the label")
    print(f"Archive members verified: {len(files)}; submission IDs match test order", flush=True)

    rules, partitions, amount = fit_transforms(data)
    model_runs = {
        split: export_features(data, split, rules, partitions["cutoff_seconds"])
        for split in ("train", "test")
    }
    test_model_schema = pq.ParquetFile(data / "model_test.parquet").schema_arrow
    train_model_schema = pq.ParquetFile(data / "model_train.parquet").schema_arrow
    check(train_model_schema.remove(train_model_schema.get_field_index(LABEL)) == test_model_schema,
          "Train/test model schemas differ beyond the label")
    actions = dict(Counter(rule["action"] for rule in rules.values()))
    print(f"Model rules: {actions}", flush=True)
    print(f"Chronological cutoff: {partitions['cutoff_seconds']:,} seconds | "
          f"fit {partitions['fit']['rows']:,} | validation {partitions['validation']['rows']:,}", flush=True)
    stats = {
        "source": {"file": source.name, "bytes": source.stat().st_size, "sha256": digest,
                   "submission_example_values": placeholder_values},
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "pyarrow": pa.__version__},
        "input": files, "analysis": {split: runs[split][0] for split in runs},
        "model": {split: model_runs[split][0] for split in model_runs}, "rule_counts": actions,
        "high_missing_threshold": HIGH_MISSING, "partitions": partitions,
        "amount_profile": amount, "model_amount_parameters": rules[LOG_AMOUNT],
        "schemas_match_excluding_label": True, "train_test_transaction_ids_disjoint": True,
        "submission_ids_match_test_in_order": True,
        "output_files": {p.name: p.stat().st_size for p in sorted(data.glob("*.parquet"))},
    }
    write_audit(evidence, runs, files, data, rules, model_runs, stats)
    print("Verification passed: join size and labels, train/test schemas, model feature completeness", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="The original ieee-fraud-detection.zip")
    parser.add_argument("--output", type=Path, required=True, help="A new directory for data and audit files")
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if output.exists():
        parser.error(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="ieee-preparation-", dir=output.parent) as temp:
        stage = Path(temp) / "results"
        stage.mkdir()
        run(arguments.archive.resolve(), stage)
        stage.rename(output)


if __name__ == "__main__":
    main()
