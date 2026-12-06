"""Descriptive analysis of the labelled IEEE-CIS transactions."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq
import scipy
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import skew

OUT = Path(__file__).resolve().parent
DEFAULT = OUT.parent / "采集与预处理交接/预处理阶段/运行结果/data/analysis_train.parquet"
CUTOFF = 12_192_900
DAY = 86_400
PRODUCTS = ["W", "C", "R", "H", "S"]
PERIODS = ["full", "fit", "validation"]
FIELDS = ["TransactionAmt"] + [f"C{i}" for i in range(1, 15)] + [f"D{i}" for i in range(1, 16)]
BASE_COLS = ["TransactionID", "TransactionDT", "ElapsedDay", "isFraud",
             "ProductCD", "card4", "card6", "HasIdentity", "DeviceType",
             "P_emaildomain", "R_emaildomain", "addr1", "addr2", "dist1", "dist2"]
COUNT = ["n", "k", "amount", "fraud_amount"]
BOOT = 2000
SEED = 4062
TABLES = {}


def store(name, data):
    TABLES[name] = data.reset_index(drop=True)
    return data


def wilson(k, n):
    z = 1.95996398454
    n = np.asarray(n, dtype="float64")
    safe = np.where(n > 0, n, np.nan)
    p = k / safe
    center = (p + z * z / (2 * safe)) / (1 + z * z / safe)
    half = z * np.sqrt(p * (1 - p) / safe + z * z / (4 * safe**2)) / (1 + z * z / safe)
    return np.maximum(0, center - half), np.minimum(1, center + half)


def agg(data, keys):
    table = data.groupby(keys, observed=True, dropna=False).agg(
        n=("isFraud", "size"), k=("isFraud", "sum"),
        amount=("TransactionAmt", "sum"), fraud_amount=("fa", "sum")).reset_index()
    table["rate"] = table.k / table.n
    table["lo"], table["hi"] = wilson(table.k, table.n)
    return table


def split(data):
    yield "full", data
    for name in PERIODS[1:]:
        yield name, data.loc[data.period.eq(name)]


def over_period(data, keys):
    return pd.concat([agg(frame, keys).assign(period=period) for period, frame in split(data)],
                     ignore_index=True)


def daily_cells(data, keys, columns):
    days = np.arange(data.ElapsedDay.min(), data.ElapsedDay.max() + 1)
    daily = agg(data, ["ElapsedDay", *keys])
    ordered = (daily.set_index(["ElapsedDay", *keys])[COUNT]
               .reindex(pd.MultiIndex.from_product([days, *columns]), fill_value=0))
    return ordered.to_numpy().reshape(len(days), -1, len(COUNT))


def resample(tensor, length=7, seed=SEED):
    """Moving blocks on consecutive relative days, trimmed to observed duration."""
    rng = np.random.default_rng(seed)
    d = len(tensor)
    size = min(length, d)
    starts = rng.integers(0, d - size + 1, (BOOT, (d + size - 1) // size))
    indices = (starts[..., None] + np.arange(size)).reshape(BOOT, -1)[:, :d]
    return tensor[indices].sum(axis=1)


def divide(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def intervals(x):
    return np.nanquantile(x, [0.025, 0.975], axis=0)


def amount_distribution(data):
    half_steps = [0, 10, 20, 35, 50, 75, 100, 150, 250, 500, 1000, np.inf]
    labels = ["<10", "10–20", "20–35", "35–50", "50–75", "75–100",
              "100–150", "150–250", "250–500", "500–1k", "≥1k"]
    amount = data.assign(band=pd.cut(data.TransactionAmt, half_steps,
                                    labels=labels, right=False))
    bins = over_period(amount, ["band"])
    all_n = data.shape[0]
    shape = []
    density = []
    edges = np.linspace(-0.7, 4.6, 107)
    for y, sub in data.groupby("isFraud"):
        arr = sub.TransactionAmt.to_numpy()
        qs = np.quantile(arr, [0, .01, .1, .25, .5, .75, .9, .99, 1])
        shape.append(dict(zip(["min", "p01", "p10", "q1", "median", "q3", "p90", "p99", "max"], qs))
                     | {"label": y, "n": len(arr), "mean": arr.mean(), "sd": arr.std(ddof=1),
                        "iqr": qs[5] - qs[3], "skew": skew(arr, bias=False),
                        "amount": arr.sum()})
        h = np.histogram(np.log10(arr), edges)[0]
        assert h.sum() == len(arr)
        density.append(pd.DataFrame({"label": y, "left": edges[:-1], "right": edges[1:],
                                     "n_bin": h, "n_label": len(arr),
                                     "density": h / len(arr) / np.diff(edges)}))
    deltas = []
    for p, sub in split(amount):
        tensor = daily_cells(sub, ["band"], [labels])
        boot = resample(tensor)
        rate = divide(boot[:, :, 1], boot[:, :, 0])
        lo, hi = intervals(rate)
        deltas.extend({"band": b, "period": p, "boot_lo": l, "boot_hi": h}
                      for b, l, h in zip(labels, lo, hi))
    assert bins.query("period == 'full'").n.sum() == all_n
    store("01_amount_bins", bins.merge(pd.DataFrame(deltas), on=["band", "period"]))
    store("01_product_amount", over_period(amount, ["band", "ProductCD"]))
    store("01_amount_shape", pd.DataFrame(shape))
    store("01_log_hist", pd.concat(density, ignore_index=True))
    ridges = []
    summaries = []
    for (product, label), frame in data.groupby(["ProductCD", "isFraud"]):
        values = frame.TransactionAmt.to_numpy()
        counts = np.histogram(np.log10(values), edges)[0]
        assert counts.sum() == len(values)
        ridges.append(pd.DataFrame({"ProductCD": product, "label": label,
                                    "left": edges[:-1], "right": edges[1:], "n_bin": counts,
                                    "density": counts / len(values) / np.diff(edges)}))
        summaries.append(dict(zip(["p10", "q1", "median", "q3", "p90"],
                                  np.quantile(values, [.1, .25, .5, .75, .9])))
                         | {"ProductCD": product, "label": label, "n": len(values)})
    store("01_product_log_hist", pd.concat(ridges, ignore_index=True))
    store("01_product_quantiles", pd.DataFrame(summaries))


def product_comparisons(data):
    a = over_period(data, ["ProductCD"])
    for count in COUNT:
        a[f"{count}_share"] = a[count] / a.groupby("period")[count].transform("sum")
    store("02_product", a)
    store("02_product_card", over_period(data, ["ProductCD", "card6"]))
    store("02_card_week", agg(data.loc[data.card6.isin(["credit", "debit"])],
                             ["ProductCD", "card6", "week"]))
    store("02_network_check", over_period(data, ["ProductCD", "card6", "card4"]))
    delta = []
    for period, frame in split(data):
        tensor = daily_cells(frame, ["ProductCD", "card6"], [PRODUCTS, ["debit", "credit"]])
        sums = tensor.sum(axis=0).reshape(-1, 2, 4)
        rates = divide(sums[:, :, 1], sums[:, :, 0])
        for length in (3, 7, 14):
            sample = resample(tensor, length).reshape(BOOT, -1, 2, 4)
            rat = divide(sample[:, :, :, 1], sample[:, :, :, 0])
            lo, hi = intervals(rat[:, :, 1] - rat[:, :, 0])
            delta.extend({"ProductCD": product, "period": period, "block_days": length,
                          "debit_n": pair[0, 0], "credit_n": pair[1, 0],
                          "debit_rate": r[0], "credit_rate": r[1],
                          "rd": r[1] - r[0], "lo": l, "hi": h}
                         for product, pair, r, l, h in zip(PRODUCTS, sums, rates, lo, hi))
    store("02_card_rd", pd.DataFrame(delta))


def time_trends(data):
    daily = agg(data, ["ElapsedDay"])
    daily["partial"] = daily.ElapsedDay.eq(data.ElapsedDay.max())
    store("03_day", daily)
    weeks = agg(data, ["week"])
    weekly_product = agg(data, ["week", "ProductCD"])
    weights = (data.ProductCD.value_counts() / len(data)).reindex(PRODUCTS)
    wp = weekly_product.pivot(index="week", columns="ProductCD", values="rate")[PRODUCTS]
    weeks["standardized"] = wp.mul(weights, axis=1).sum(axis=1, min_count=len(PRODUCTS)).to_numpy()
    store("03_week", weeks)
    store("03_week_product", weekly_product)
    store("03_hour_product", agg(data, ["hour", "ProductCD"]))
    effects = []
    contrasts = []
    last_week = int(weeks.week.max())
    for windows in (3, 4, 5):
        start = data.loc[data.week.le(windows)]
        end = data.loc[data.week.gt(last_week - windows)]
        counts = [daily_cells(fr, ["ProductCD"], [PRODUCTS]) for fr in (start, end)]
        def calculate(early, late):
            w0 = divide(early[..., 0], early[..., 0].sum(axis=-1, keepdims=True))
            w1 = divide(late[..., 0], late[..., 0].sum(axis=-1, keepdims=True))
            r0 = divide(early[..., 1], early[..., 0])
            r1 = divide(late[..., 1], late[..., 0])
            mix = (w1 - w0) * (r1 + r0) / 2
            risk = (r1 - r0) * (w1 + w0) / 2
            return mix, risk
        raw = [c.sum(axis=0) for c in counts]
        mix, risk = calculate(*raw)
        rate0, rate1 = [c[:, 1].sum() / c[:, 0].sum() for c in raw]
        assert np.isclose((mix + risk).sum(), rate1 - rate0)
        # Different streams for the two nonoverlapping windows.
        b0, b1 = [resample(c, seed=SEED + i) for i, c in enumerate(counts)]
        bmix, brisk = calculate(b0, b1)
        for part, vals, boot in [("composition", mix, bmix), ("within", risk, brisk),
                                 ("net", mix + risk, bmix + brisk)]:
            lo, hi = intervals(np.column_stack([boot, boot.sum(axis=1)]))
            for g, e, l, h in zip([*PRODUCTS, "Total"], [*vals, vals.sum()], lo, hi):
                effects.append({"weeks_each": windows, "component": part,
                                "ProductCD": g, "effect": e, "lo": l, "hi": h})
        for phase, time_frame, raw_counts in zip(["early", "late"], [start, end], raw):
            v = agg(time_frame, ["ProductCD"])
            assert raw_counts[:, 0].sum() == len(time_frame)
            contrasts.append(v.assign(weeks_each=windows, phase=phase,
                                      week_first=time_frame.week.min(), week_last=time_frame.week.max(),
                                      product_weight=v.n / len(time_frame)))
    store("03_decomposition", pd.DataFrame(effects))
    store("03_windows", pd.concat(contrasts))


def identity_structure(data, test_source):
    b = over_period(data, ["ProductCD", "HasIdentity"])
    store("04_identity", b)
    test = pd.read_parquet(test_source, columns=["ProductCD", "HasIdentity"])
    coverage = pd.concat([
        frame.groupby("ProductCD").HasIdentity.agg(n="size", matched="sum").reset_index().assign(sample=name)
        for name, frame in [("labelled", data), ("test", test)]], ignore_index=True)
    coverage["coverage"] = coverage.matched / coverage.n
    store("04_coverage", coverage)
    observed = data.loc[data.HasIdentity.eq(1)]
    store("04_matched_devices", over_period(observed, ["ProductCD", "DeviceType"]))
    both = observed.loc[observed.DeviceType.isin(["desktop", "mobile"])]
    store("04_device_week", agg(both, ["ProductCD", "DeviceType", "week"]))
    products = ["C", "R", "H", "S"]
    assert set(both.ProductCD.unique()) == set(products)
    results = []
    tensor = daily_cells(both, ["ProductCD", "DeviceType"], [products, ["desktop", "mobile"]])
    volume = tensor.sum(axis=0).reshape(4, 2, 4)
    weights = volume[:, :, 0].sum(axis=1)
    weights /= weights.sum()
    r = divide(volume[:, :, 1], volume[:, :, 0])
    for length in (3, 7, 14):
        sample = resample(tensor, length).reshape(BOOT, 4, 2, 4)
        rs = divide(sample[:, :, :, 1], sample[:, :, :, 0])
        boot = rs[:, :, 1] - rs[:, :, 0]
        crude = divide(sample.sum(axis=1)[:, :, 1], sample.sum(axis=1)[:, :, 0])
        crude_r = divide(volume.sum(axis=0)[:, 1], volume.sum(axis=0)[:, 0])
        draws = np.column_stack([boot, boot @ weights, crude[:, 1] - crude[:, 0]])
        lo, hi = intervals(draws)
        groups = [*products, "Standardized", "Crude"]
        if length == 7:
            density = []
            for i, product in enumerate(groups):
                valid = draws[np.isfinite(draws[:, i]), i]
                counts, edges = np.histogram(valid, bins=50)
                density.append(pd.DataFrame({"ProductCD": product, "left": edges[:-1],
                                             "right": edges[1:], "count": counts,
                                             "density": counts / (len(valid) * np.diff(edges))}))
            store("04_device_boot", pd.concat(density, ignore_index=True))
        for i, (p, rates) in enumerate(zip(groups,
                                          np.vstack([r, weights @ r, crude_r]))):
            results.append({"ProductCD": p, "block_days": length, "desktop_rate": rates[0],
                            "mobile_rate": rates[1], "rd": rates[1] - rates[0], "lo": lo[i], "hi": hi[i]})
    store("04_device_rd", pd.DataFrame(results))


def amount_abc(data):
    profiles = {}
    for name, fr in split(data):
        gr = agg(fr, ["TransactionAmt"]).sort_values("TransactionAmt", ascending=False)
        totals = gr[COUNT].sum()
        for col in COUNT:
            gr[f"{col}_covered"] = gr[col].cumsum() / totals[col]
        profiles[name] = gr
    early = profiles["fit"]
    high, mid = [early.loc[early.fraud_amount_covered.ge(p), "TransactionAmt"].iloc[0] for p in (.80, .95)]
    limits = pd.DataFrame({"class": ["A", "B", "C"], "amount_lower_inclusive": [high, mid, 0],
                           "amount_upper_exclusive": [np.inf, high, mid],
                           "fit_target_cumulative_amount": [.80, .95, 1]})
    store("05_abc_cutoffs", limits)
    data = data.assign(abc=np.select([data.TransactionAmt.ge(high), data.TransactionAmt.ge(mid)],
                                    ["A", "B"], default="C"))
    for keys, stem in [(["abc"], "05_abc_period"), (["ProductCD", "abc"], "05_abc_product")]:
        table = over_period(data, keys)
        for count in COUNT:
            table[f"{count}_share"] = table[count] / table.groupby(
                [*keys[:-1], "period"])[count].transform("sum")
        store(stem, table)
    curves = []
    for name, gr in profiles.items():
        gr = gr.reset_index(drop=True)
        # Keep all knots for the source CSV. The plot shares the full tied-value frontier.
        gr = gr[["TransactionAmt", "n_covered", "k_covered", "fraud_amount_covered"]]
        curves.append(gr.assign(period=name))
    store("05_frontiers", pd.concat(curves))
    table = []
    for name, frame in split(data):
        for th in [high, mid, 50, 100, 250, 500, 1000]:
            flag = frame.TransactionAmt.ge(th)
            arr = daily_cells(frame.assign(flag=flag), ["flag"], [[False, True]])
            sums = arr.sum(axis=0)
            x = resample(arr)
            lo, hi = intervals(divide(x[:, 1], x.sum(axis=1)))
            record = {"period": name, "threshold": th}
            for i, metric in enumerate(COUNT):
                record[metric] = sums[1, i]
                record[f"{metric}_share"] = sums[1, i] / sums[:, i].sum()
                record[f"{metric}_share_lo"], record[f"{metric}_share_hi"] = lo[i], hi[i]
            table.append(record)
    store("05_thresholds", pd.DataFrame(table))


def correlations(data):
    results = {}
    masks = {}
    for period, frame in split(data):
        print(f"Correlation: {period} ({len(frame):,} transactions)", flush=True)
        num = frame[FIELDS]
        m = num.notna().to_numpy(dtype=np.int32)
        n = m.T @ m
        rho = num.corr(method="spearman", min_periods=1000).to_numpy()
        results[period], masks[period] = rho, n
    r = results["fit"]
    # Undefined pairs stay blank in the results. Use a neutral distance only for leaf ordering.
    d = np.where(np.isfinite(r), np.clip(1 - r, 0, 2), 1)
    np.fill_diagonal(d, 0)
    tree = linkage(squareform(d), method="average", optimal_ordering=True)
    order = leaves_list(tree)
    pdict = {"feature": np.array(FIELDS)[order],
             "family": ["Amount" if i == 0 else FIELDS[i][0] for i in order],
             "position": np.arange(len(FIELDS))}
    store("06_order", pd.DataFrame(pdict))
    store("06_linkage", pd.DataFrame(tree, columns=["left", "right", "distance", "members"]))
    row, col = np.indices((len(FIELDS), len(FIELDS)))
    correlation = pd.DataFrame({"row": np.array(FIELDS)[row.ravel()],
                                "col": np.array(FIELDS)[col.ravel()]})
    for p in PERIODS:
        correlation[f"rho_{p}"] = results[p].ravel()
        correlation[f"n_{p}"] = masks[p].ravel()
    correlation["delta"] = correlation.rho_validation - correlation.rho_fit
    correlation["strong_both"] = (
        correlation.rho_fit.abs().ge(.8) & correlation.rho_validation.abs().ge(.8)
        & (np.sign(correlation.rho_fit) == np.sign(correlation.rho_validation))
        & correlation.row.ne(correlation.col))
    store("06_correlations", correlation)
    upper = correlation.loc[row.ravel() < col.ravel()]
    store("06_pairs_ranked", upper.assign(abs_change=upper.delta.abs())
          .sort_values("abs_change", ascending=False))
    stratified = []
    for period, frame in split(data):
        for product, group in frame.groupby("ProductCD"):
            for left, right in [("C8", "C10"), ("D5", "D7"), ("C6", "D13")]:
                joint = group[[left, right]].dropna()
                distinct = joint.nunique()
                rho = (joint[left].corr(joint[right], method="spearman")
                       if len(joint) >= 1000 and distinct.min() > 1 else np.nan)
                stratified.append({"period": period, "ProductCD": product, "row": left,
                                   "col": right, "rho": rho, "n": len(joint),
                                   "distinct_row": distinct[left], "distinct_col": distinct[right]})
    store("06_selected_by_product", pd.DataFrame(stratified))


def exploration_record(data):
    email = np.select(
        [data.P_emaildomain.isna() & data.R_emaildomain.isna(),
         data.R_emaildomain.isna(), data.P_emaildomain.isna(),
         data.P_emaildomain.eq(data.R_emaildomain).fillna(False)],
        ["neither", "P only", "R only", "same"], default="different")
    e = data.assign(email_pattern=email)
    store("X_email_pattern", over_period(e, ["ProductCD", "email_pattern"]))
    prof = []
    for field in ["addr1", "addr2", "dist1", "dist2", "DeviceType"]:
        prof.append(agg(data.assign(observed=data[field].notna()), ["observed"]).assign(field=field))
    store("X_field_presence", pd.concat(prof, ignore_index=True))
    store("X_email_P", agg(data, ["P_emaildomain"]).sort_values("n", ascending=False))
    store("X_email_R", agg(data, ["R_emaildomain"]).sort_values("n", ascending=False))


def export(out):
    dest = out / "绘图源数据"
    dest.mkdir(parents=True, exist_ok=True)
    for name, frame in TABLES.items():
        frame.to_csv(dest / f"{name}.csv", index=False, encoding="utf-8-sig")
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    with pd.ExcelWriter(out / "统计结果与绘图数据.xlsx", engine="openpyxl") as writer:
        index = pd.DataFrame({"table": list(TABLES),
                              "worksheet": [n if n != "05_frontiers" else "CSV only" for n in TABLES],
                              "rows": [len(x) for x in TABLES.values()],
                              "csv": [f"绘图源数据/{n}.csv" for n in TABLES]})
        index.to_excel(writer, sheet_name="索引", index=False)
        for name, frame in TABLES.items():
            # The exact frontier remains in CSV, avoiding a large worksheet.
            if name != "05_frontiers":
                frame.replace({np.inf: "∞"}).to_excel(writer, sheet_name=name, index=False)
        for ws in writer.book:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.fill = PatternFill("solid", fgColor="27546A")
                cell.font = Font(name="Calibri", bold=True, color="FFFFFF")
                cell.alignment = Alignment(horizontal="left")
                width = min(39, max([12, len(str(cell.value)) + 3]
                                    + [len(str(v.value)) + 3 for v in list(ws.columns)[cell.column - 1][:20]
                                       if isinstance(v.value, str)]))
                ws.column_dimensions[get_column_letter(cell.column)].width = width
            for cells in ws.iter_rows(min_row=2):
                for cell in cells:
                    if isinstance(cell.value, float):
                        cell.number_format = "0.000000" if abs(cell.value) < 1 else "#,##0.000"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DEFAULT)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    test = args.test or args.train.with_name("analysis_test.parquet")
    args.output.mkdir(parents=True, exist_ok=True)
    train = args.train
    t = pd.read_parquet(train, columns=[*BASE_COLS, *FIELDS])
    assert t.TransactionID.is_unique and t.isFraud.isin([0, 1]).all()
    assert t[["TransactionDT", "TransactionAmt", "ProductCD", "HasIdentity"]].notna().all().all()
    assert t.TransactionAmt.gt(0).all()
    assert (t.TransactionDT // DAY == t.ElapsedDay).all()
    t["fa"] = t.TransactionAmt * t.isFraud
    t["period"] = np.where(t.TransactionDT.lt(CUTOFF), "fit", "validation")
    first = int(t.TransactionDT.min())
    assert first % DAY == 0
    t["week"] = (t.TransactionDT - first) // (7 * DAY) + 1
    t["hour"] = (t.TransactionDT // 3600) % 24
    baseline = []
    print(f"Read {len(t):,} labelled transactions and {t.isFraud.sum():,} fraud labels", flush=True)
    for p, sub in split(t):
        baseline.append({"period": p, "rows": len(sub), "fraud": int(sub.isFraud.sum()),
                         "rate": float(sub.isFraud.mean()), "match": int(sub.HasIdentity.sum()),
                         "time_min": int(sub.TransactionDT.min()), "time_max": int(sub.TransactionDT.max()),
                         "transaction_amount_usd": float(sub.TransactionAmt.sum()),
                         "fraud_amount_usd": float(sub.fa.sum())})
    store("00_baseline", pd.DataFrame(baseline))
    sample_cols = ["TransactionID", "TransactionDT", "isFraud", "TransactionAmt",
                   "ProductCD", "card6", "HasIdentity", "DeviceType"]
    store("00_input_example", t[sample_cols].head(8))
    amount_distribution(t)
    product_comparisons(t)
    time_trends(t)
    identity_structure(t, test)
    amount_abc(t)
    exploration_record(t)
    correlations(t)
    export(args.output)
    hashes = {}
    for source in [train, test]:
        with source.open("rb") as handle:
            hashes[source.name] = {"sha256": hashlib.file_digest(handle, "sha256").hexdigest(),
                                   "rows": pq.ParquetFile(source).metadata.num_rows,
                                   "columns": len(pq.ParquetFile(source).schema_arrow)}
    footprint = {"input": hashes, "cutoff_seconds": CUTOFF, "bootstrap_iterations": BOOT,
                 "seed": SEED, "periods": baseline,
                 "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                              "numpy": np.__version__, "pyarrow": pyarrow.__version__,
                              "scipy": scipy.__version__},
                 "tables": {name: len(table) for name, table in TABLES.items()}}
    (args.output / "统计运行摘要.json").write_text(json.dumps(footprint, indent=2), encoding="utf-8")
    print(f"Wrote {len(TABLES)} source tables and an Excel workbook", flush=True)


if __name__ == "__main__":
    main()
