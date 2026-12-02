"""Dataset loading and cleaning (assumptions A9, A11, A12), a synthetic dataset, and a file inventory."""

import glob
import os
import time

import numpy as np
import pandas as pd

# file_globs: alternatives tried in order; each is a pattern or a tuple of patterns, and the first alternative
# that matches any file is used. label_cols: candidates, matched case-insensitively. benign: lower-cased labels.
DATASET_SPECS = {
    # Single CSV; class3 is Normal/Attack, class1/class2 are finer labels.
    "x_iiotid": dict(file_globs=["*.parquet", "*.csv"], label_cols=["class3"], benign={"normal"},
                     drop_cols=["Date", "Timestamp", "Scr_IP", "Des_IP"]),
    # Official partition files UNSW_NB15_training-set / UNSW_NB15_testing-set.
    "unsw_nb15": dict(file_globs=["*set.parquet", "*set.csv"], label_cols=["label"], benign={"0", "0.0", "false"},
                      drop_cols=["id", "proto", "service", "state"]),
    # Target is 0/1; Traffic holds the attack name. Only the corrected release is read (A12).
    "wustl_iiot": dict(file_globs=["wustl_corrected.csv", "*.parquet", "*.csv"], label_cols=["Target", "Label"],
                       benign={"0", "0.0", "false", "normal"},
                       drop_cols=["StartTime", "LastTime", "SrcAddr", "DstAddr"]),
    # FINAL_CSV split; flags are hex strings; target is legitimate / attack name.
    "mqttset": dict(file_globs=[("train70.csv", "test30.csv"), ("train70_reduced.csv", "test30_reduced.csv"), "*.csv"],
                    label_cols=["target"], benign={"legitimate"}, drop_cols=[]),
    # Per-day Parquet files (day name in the file name), Label = Benign / attack name.
    "cicids2017": dict(file_globs=["*.parquet", "*.csv"], label_cols=["Label"], benign={"benign"}, drop_cols=[]),
    # One CSV per capture day; some files repeat the header inside the data.
    "cicids2018": dict(file_globs=["*.parquet", "*.csv"], label_cols=["Label"], benign={"benign"},
                       drop_cols=["Src Port"]),
}
LABEL_LIKE = {"label", "labels", "attack_cat", "attack", "attack_type", "type", "category", "subcategory",
              "class", "class1", "class2", "class3", "traffic", "target", "classlabel"}
ID_COLS = {"flow id", "flow_id", "src ip", "dst ip", "source ip", "destination ip", "src_ip", "dst_ip",
           "srcaddr", "dstaddr", "scr_ip", "des_ip", "timestamp", "date", "starttime", "lasttime", "stime", "ltime"}
NA_STRINGS = {"", "nan", "na", "n/a", "none", "null", "inf", "-inf", "+inf", "infinity", "-infinity", "?", "-"}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def stratified_idx(y, frac, rng):
    if frac >= 1.0:
        return np.arange(len(y))
    out = []
    for c in np.unique(y):
        ci = np.flatnonzero(y == c)
        out.append(rng.choice(ci, max(1, int(round(len(ci) * frac))), replace=False))
    return np.sort(np.concatenate(out))


def resolve_dir(name, cfg, input_root):
    """Configured folder, else a folder with the same name anywhere in the top 4 levels of input_root."""
    d = cfg["DATA_DIRS"].get(name)
    if d and os.path.isdir(d):
        return d
    slug = os.path.basename(os.path.normpath(d)) if d else name
    if os.path.isdir(input_root):
        for root, dirs, _ in os.walk(input_root):
            if slug in dirs:
                log(f"{name}: {d} not found, using {os.path.join(root, slug)}")
                return os.path.join(root, slug)
            if os.path.relpath(root, input_root).count(os.sep) >= 3:
                dirs[:] = []
    raise FileNotFoundError(f"{name}: folder {d} not found under {input_root}; download the dataset (README)")


def find_files(spec, root):
    for alt in spec["file_globs"]:
        pats = alt if isinstance(alt, tuple) else (alt,)
        files = sorted({f for p in pats for f in glob.glob(os.path.join(root, "**", p), recursive=True)})
        if files:
            log(f"Using {len(files)} file(s) matching {pats} under {root}")
            return files
    raise FileNotFoundError(f"No files matching {spec['file_globs']} under {root}")


def read_parquet(path):
    df = pd.read_parquet(path)
    for c in df.columns:                              # categorical columns -> plain values before numeric coercion
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(object)
    return df


def iter_chunks(path, chunksize):
    if path.endswith(".parquet"):
        yield read_parquet(path)
    else:
        yield from pd.read_csv(path, chunksize=chunksize, low_memory=False, encoding_errors="replace")


def read_head(path, n=20_000):
    if path.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
            df = next(pq.ParquetFile(path).iter_batches(batch_size=n)).to_pandas()
            return df.apply(lambda s: s.astype(object) if isinstance(s.dtype, pd.CategoricalDtype) else s)
        except Exception:
            return read_parquet(path).head(n)
    return pd.read_csv(path, nrows=n, low_memory=False, encoding_errors="replace")


def count_rows(path):
    """Exact for Parquet (metadata); estimated for CSV from the size of the first 20k lines."""
    if path.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
            return pq.ParquetFile(path).metadata.num_rows
        except Exception:
            return len(read_parquet(path))
    with open(path, "rb") as fh:
        lines = [line for line in (fh.readline() for _ in range(20_001)) if line]
    if len(lines) < 20_001:
        return max(len(lines) - 1, 0)
    return int(os.path.getsize(path) / (sum(map(len, lines[1:])) / (len(lines) - 1)))


def pick_label(columns, spec):
    low = {c.lower(): c for c in columns}
    return next((low[c.lower()] for c in spec["label_cols"] if c.lower() in low), None)


def feature_columns(columns, label, spec):
    """Columns kept as candidate features, and the ones dropped by name (ids, times, other labels)."""
    by_name = {c.lower() for c in spec["drop_cols"]} | ID_COLS | LABEL_LIKE
    keep = [c for c in columns if c != label and c.lower() not in by_name]
    return keep, [c for c in columns if c != label and c.lower() in by_name]


def hex_to_float(v):
    try:
        return float(int(v, 16))
    except OverflowError:
        return float("inf")


def to_numeric_col(s):
    """Float64 values (true/false -> 1/0, 0x.. hex -> int) plus counts of unparseable and non-empty values."""
    if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
        return s.to_numpy(dtype=np.float64, na_value=np.nan), 0, int(s.notna().sum())
    low = s.astype(str).str.strip().str.lower()
    out = pd.to_numeric(low, errors="coerce")
    miss = out.isna() & s.notna()
    if miss.any():
        tl = low[miss]
        out[miss] = tl.map({"true": 1.0, "false": 0.0})
        hexm = tl.str.fullmatch(r"0x[0-9a-f]+")
        if hexm.any():
            out[hexm[hexm].index] = tl[hexm].map(hex_to_float)
    empty = low.isin(NA_STRINGS) | s.isna()
    bad = (out.isna() | np.isinf(out)) & ~empty      # e.g. a hex payload read as a huge float
    return out.to_numpy(np.float64), int(bad.sum()), int((~empty).sum())


def load_real(name, seed, cfg, input_root):
    spec = DATASET_SPECS[name]
    root = resolve_dir(name, cfg, input_root)
    files = find_files(spec, root)
    counts = {f: count_rows(f) for f in files}
    total = sum(counts.values())
    dup = [n for n in set(counts.values()) if list(counts.values()).count(n) > 1 and n > 1000]
    if dup:
        log(f"WARNING {name}: files with identical row counts {dup}; check they are not two releases "
            f"of the same data: {[os.path.basename(f) for f, n in counts.items() if n in dup]}")
    frac = min(1.0, 1.1 * cfg["MAX_ROWS"] / max(total, 1))
    log(f"{name}: ~{total:,} rows in {len(files)} file(s); sampling fraction {frac:.4f}")
    rng = np.random.default_rng(seed)
    frames, bad, nonempty, by_name, labels_used = [], {}, {}, set(), set()
    for f in files:
        base, seen, kept, att = os.path.basename(f), 0, 0, 0
        for chunk in iter_chunks(f, cfg["CSV_CHUNK"]):
            chunk.columns = chunk.columns.astype(str).str.strip()
            lab = pick_label(chunk.columns, spec)
            if lab is None:
                log(f"skip {base} (none of {spec['label_cols']} found)")
                break
            labels_used.add(lab)
            ls = chunk[lab].astype(str).str.strip().str.lower()
            ok = (ls != lab.lower()).to_numpy()        # repeated header lines inside the data
            chunk, ls = chunk[ok], ls[ok]
            if len(chunk) == 0:
                continue
            y = (~ls.isin(spec["benign"])).to_numpy(np.int8)
            idx = stratified_idx(y, frac, rng)
            sub = chunk.iloc[idx]
            cols, dropped = feature_columns(sub.columns, lab, spec)
            by_name.update(dropped)
            part = {}
            for c in cols:
                part[c], nb, ne = to_numeric_col(sub[c])
                bad[c] = bad.get(c, 0) + nb
                nonempty[c] = nonempty.get(c, 0) + ne
            part = pd.DataFrame(part)
            part["__y"], part["__src"] = y[idx], base
            frames.append(part)
            seen, kept, att = seen + len(y), kept + len(idx), att + int(y.sum())
        if seen:
            log(f"{base}: {seen:,} rows -> kept {kept:,} (attack share {att / seen:.3f})")
    if not frames:
        raise ValueError(f"{name}: no rows loaded (label column {spec['label_cols']} not found in any file)")
    data = pd.concat(frames, ignore_index=True)
    del frames
    feats = [c for c in data.columns if not c.startswith("__")]
    categorical = [c for c in feats if bad.get(c, 0) > cfg["CATEGORICAL_MAX_BAD"] * max(nonempty.get(c, 0), 1)]
    feats = [c for c in feats if c not in categorical]
    data[feats] = data[feats].replace([np.inf, -np.inf], np.nan)
    nan_share = data[feats].isna().mean()
    mostly_nan = [c for c in feats if nan_share[c] > cfg["MAX_NAN_COL"]]
    feats = [c for c in feats if c not in mostly_nan]
    big = (data[feats].abs() > cfg["F32_CLIP"]).sum()
    clipped = {c: int(v) for c, v in big.items() if v}
    if clipped:
        data[feats] = data[feats].clip(-cfg["F32_CLIP"], cfg["F32_CLIP"])
    n0, att0 = len(data), float(data["__y"].mean())
    data = data.dropna(subset=feats)
    lost = 1 - len(data) / n0
    log(f"{name}: attack share {att0:.3f} before and {data['__y'].mean():.3f} after dropping NaN/inf rows "
        f"({lost:.1%} of rows); values clipped to +-{cfg['F32_CLIP']:.0e}: {clipped or 'none'}")
    if lost > 0.10:
        log(f"WARNING {name}: {lost:.1%} of rows dropped for NaN/inf; worst columns: "
            f"{nan_share[feats].sort_values(ascending=False).head(5).round(3).to_dict()}")
    constant = [c for c in feats if data[c].nunique() <= 1]
    feats = [c for c in feats if c not in constant]
    if len(data) > cfg["MAX_ROWS"]:
        data = data.iloc[stratified_idx(data["__y"].to_numpy(), cfg["MAX_ROWS"] / len(data), rng)]
    info = dict(dir=root, files=[os.path.basename(f) for f in files], label=sorted(labels_used), est_rows=total,
                sample_frac=frac, rows_lost_nan=round(lost, 4), attack_share_before_nan_drop=round(att0, 4),
                clipped_values=clipped, dropped_by_name=sorted(by_name),
                dropped_categorical=categorical, dropped_mostly_nan=mostly_nan, dropped_constant=constant)
    log(f"{name}: dropped by name {info['dropped_by_name']}; categorical {categorical}; "
        f">{cfg['MAX_NAN_COL']:.0%} NaN {mostly_nan}; constant {constant}; {lost:.1%} rows lost to NaN/inf")
    return data[feats].to_numpy(np.float32), data["__y"].to_numpy(np.int8), data["__src"].to_numpy(), feats, info


def load_synthetic(seed, n, d=40, c=5):
    """Drifting benign concepts with shifted attacks; heavy-tailed like flow features. Used for tests."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, d)
    Xs, ys, ss = [], [], []
    for t in range(c):
        mu = base + 0.8 * t * rng.normal(0, 1, d)
        nb, na = int(n / c * 0.8), n // c - int(n / c * 0.8)
        Xb = rng.normal(mu, 1.0, (nb, d))
        Xa = rng.normal(mu, 1.0, (na, d))
        cols = rng.choice(d, 8, replace=False)
        Xa[:, cols] += rng.choice([-3.0, 3.0], size=8)
        X = np.vstack([Xb, Xa])
        X[:, : d // 2] = np.exp(X[:, : d // 2] / 2)  # heavy tails
        Xs.append(X)
        ys.append(np.r_[np.zeros(nb), np.ones(na)])
        ss += [f"concept{t}"] * (nb + na)
    return (np.vstack(Xs).astype(np.float32), np.concatenate(ys).astype(np.int8), np.array(ss),
            [f"f{i}" for i in range(d)])


def load_dataset(name, seed, cfg, input_root):
    """(X, y, source file per row, feature names, info) for a dataset name, or 'synthetic'."""
    if name == "synthetic":
        return (*load_synthetic(seed, cfg["MAX_ROWS"]), dict(dir="synthetic"))
    return load_real(name, seed, cfg, input_root)


def inventory(name, cfg, input_root):
    """Folder, files, label column and dropped columns of one dataset, from its first 20k rows."""
    spec = DATASET_SPECS[name]
    root = resolve_dir(name, cfg, input_root)
    files = find_files(spec, root)
    for f in files[:12]:
        print(f"   {os.path.relpath(f, root)}  ({os.path.getsize(f) / 1e6:,.1f} MB)")
    if len(files) > 12:
        print(f"   ... and {len(files) - 12} more")
    head = read_head(files[0])
    head.columns = head.columns.astype(str).str.strip()
    lab = pick_label(head.columns, spec)
    if lab is None:
        raise ValueError(f"none of {spec['label_cols']} in {os.path.basename(files[0])}; columns: {list(head.columns)}")
    head = head[head[lab].astype(str).str.strip().str.lower() != lab.lower()]   # repeated header lines
    vc = head[lab].astype(str).str.strip().value_counts().head(8).to_dict()
    cols, dropped = feature_columns(head.columns, lab, spec)
    categorical = []
    for c in cols:
        _, nb, ne = to_numeric_col(head[c])
        if nb > cfg["CATEGORICAL_MAX_BAD"] * max(ne, 1):
            categorical.append(c)
    benign_seen = any(str(v).lower() in spec["benign"] for v in vc)
    print(f"   label '{lab}': {vc}")
    print(f"   {len(head.columns)} columns; dropped by name {dropped}; categorical {categorical}; "
          f"{len(cols) - len(categorical)} numeric candidates")
    if not benign_seen:
        print(f"   NOTE: none of the benign values {sorted(spec['benign'])} among the first rows' top labels")
    return dict(dataset=name, status="ok", files=len(files), label=lab, numeric_cols=len(cols) - len(categorical))
