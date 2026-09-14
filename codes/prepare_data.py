# Dataset audit, 64-bit pHash near-duplicate grouping, splits, and leakage checks.
import argparse
from collections import Counter
import cv2, imagehash, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from train import CLASS_NAMES, FIGURES_DIR, RAW_DIR, SPLITS_DIR, TABLES_DIR, load_metadata

README_COUNTS = {"Cell": 1877, "Cell-Multi": 1288, "Cracking": 941, "Hot-Spot": 251, "Hot-Spot-Multi": 247, "Shadowing": 1056,
                 "Diode": 1499, "Diode-Multi": 175, "Vegetation": 1639, "Soiling": 205, "Offline-Module": 828, "No-Anomaly": 10000}
SEED, MAX_DIST = 42, 10

def audit(df):
    on_disk = {f"images/{p.name}" for p in (RAW_DIR / "images").glob("*")}
    missing = set(df["file"]) - on_disk
    print(f"metadata: {len(df)} | missing: {len(missing)} | extra: {len(on_disk - set(df['file']))}")
    if missing: raise SystemExit("missing images in data/raw")
    sizes, hashes = Counter(), []
    for f in df["file"]:
        with Image.open(RAW_DIR / f) as img:
            sizes[(img.height, img.width, len(img.getbands()))] += 1
            hashes.append(int(str(imagehash.phash(img)), 16))
    print("sizes (h, w, ch):", dict(sizes))
    return np.array(hashes, dtype=np.uint64)

def save_figures(df, table, pairs):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(table["label"], table["count"], color="#4C72B0"); ax.bar_label(bars, fontsize=8)
    ax.set_ylabel("Number of images"); ax.set_title("InfraredSolarModules: images per class")
    ax.tick_params(axis="x", rotation=45); plt.setp(ax.get_xticklabels(), ha="right")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "class_counts.png", dpi=150); plt.close(fig)

    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(len(CLASS_NAMES), 5, figsize=(4.5, len(CLASS_NAMES) * 1.35))
    for r, name in enumerate(CLASS_NAMES):
        for c, f in enumerate(rng.choice(df.loc[df["label"] == name, "file"].to_numpy(), 5, replace=False)):
            axes[r, c].axis("off"); axes[r, c].imshow(cv2.imread(str(RAW_DIR / f), cv2.IMREAD_GRAYSCALE), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axes[r, 0].text(-4, 20, name, ha="right", va="center", fontsize=8)
    axes[0, 2].set_title(f"5 random samples per class (seed {SEED})", fontsize=9)
    fig.subplots_adjust(left=0.3, wspace=0.1, hspace=0.15); fig.savefig(FIGURES_DIR / "sample_grid.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    dists = [0, 2, 4, 6, 8]
    fig, axes = plt.subplots(len(dists), 8, figsize=(8.8, len(dists) * 1.6))
    for r, d in enumerate(dists):
        at_d = pairs[pairs["distance"] == d]; norm, anom = at_d[at_d["label"] == "No-Anomaly"], at_d[at_d["label"] != "No-Anomaly"]
        n_a = min(len(anom), 8 - min(len(norm), 4)); n_n = min(len(norm), 8 - n_a)
        picks = pd.concat([norm.iloc[rng.choice(len(norm), n_n, replace=False)] if n_n else norm.iloc[:0], anom.iloc[rng.choice(len(anom), n_a, replace=False)] if n_a else anom.iloc[:0]])
        for c in range(8):
            axes[r, c].axis("off")
            if c < len(picks):
                a, b = [cv2.imread(str(RAW_DIR / picks.iloc[c][k]), cv2.IMREAD_GRAYSCALE) for k in ("file_a", "file_b")]
                axes[r, c].imshow(np.hstack([a, np.full((a.shape[0], 3), 255, dtype=np.uint8), b]), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                axes[r, c].set_title(picks.iloc[c]["label"], fontsize=6)
        axes[r, 0].text(-6, 20, f"d = {d}\n({len(at_d)} pairs)", ha="right", va="center", fontsize=8)
    fig.subplots_adjust(left=0.12, wspace=0.15, hspace=0.35); fig.savefig(FIGURES_DIR / "phash_pair_examples.png", dpi=150, bbox_inches="tight"); plt.close(fig)

def close_pairs(df, hashes, chunk=500):
    parts = []
    for label in CLASS_NAMES:
        idx = np.flatnonzero(df["label"].to_numpy() == label); codes, files = hashes[idx], df["file"].to_numpy()[idx]
        for s in range(0, len(codes), chunk):
            dist = np.bitwise_count(codes[s:s + chunk, None] ^ codes[None, :]).astype(np.int16)
            ii, jj = np.nonzero((np.arange(len(codes))[None, :] > np.arange(s, s + len(dist))[:, None]) & (dist <= MAX_DIST))
            parts.append(pd.DataFrame({"file_a": files[ii + s], "file_b": files[jj], "label": label, "distance": dist[ii, jj]}))
    return pd.concat(parts, ignore_index=True)

def make_groups(df, pairs):
    def root(p, i):
        while p[i] != i: p[i] = p[p[i]]; i = p[i]
        return i
    idx, parent = {f: i for i, f in enumerate(df["file"])}, list(range(len(df)))
    for a, b in zip(pairs["file_a"], pairs["file_b"]):
        ra, rb = root(parent, idx[a]), root(parent, idx[b])
        if ra != rb: parent[max(ra, rb)] = min(ra, rb)
    groups = {}
    return np.array([groups.setdefault(root(parent, i), len(groups)) for i in range(len(df))])

def make_splits(df):
    fold = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED).split(df, df["label_id"], df["group_id"])): fold[idx] = k
    df["group_split"] = np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))
    tr, rest = train_test_split(df.index, test_size=0.30, stratify=df["label_id"], random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=df.loc[rest, "label_id"], random_state=SEED)
    df["random_split"] = "train"; df.loc[va, "random_split"] = "val"; df.loc[te, "random_split"] = "test"
    _, p_va = train_test_split(df.index, test_size=0.20, stratify=df["label_id"], random_state=SEED)
    df["paper_split"] = "train"; df.loc[p_va, "paper_split"] = "val"

def leakage_row(df, scheme, pairs, threshold):
    where = df.set_index("file")[scheme]; sa, sb, has_test = pairs["file_a"].map(where), pairs["file_b"].map(where), (df[scheme] == "test").any()
    cross = lambda a, b: int((((sa == a) & (sb == b)) | ((sa == b) & (sb == a))).sum())
    twin = lambda p: len(set(pairs.loc[(sa == p) & (sb == "train"), "file_a"]) | set(pairs.loc[(sb == p) & (sa == "train"), "file_b"]))
    return {"split": scheme.replace("_split", ""), "threshold": threshold, "groups_crossing_parts": int((df.groupby("group_id")[scheme].nunique() > 1).sum()),
            "pairs_train_val": cross("train", "val"), "pairs_train_test": cross("train", "test") if has_test else np.nan,
            "pairs_val_test": cross("val", "test") if has_test else np.nan, "val_images_with_train_twin": twin("val"), "test_images_with_train_twin": twin("test") if has_test else np.nan}

def main():
    p = argparse.ArgumentParser(); p.add_argument("--threshold", type=int, default=4); threshold = p.parse_args().threshold
    df = load_metadata(); hashes = audit(df); counts = df["label"].value_counts().reindex(CLASS_NAMES).fillna(0).astype(int)
    table = pd.DataFrame({"label": CLASS_NAMES, "count": counts.values, "percent": (100 * counts.values / counts.sum()).round(2), "readme_count": [README_COUNTS[c] for c in CLASS_NAMES]})
    table["matches_readme"] = table["count"] == table["readme_count"]; table.to_csv(TABLES_DIR / "class_counts.csv", index=False)
    pairs = close_pairs(df, hashes)
    pairs.groupby(["distance", "label"]).size().unstack(fill_value=0).reindex(columns=CLASS_NAMES, fill_value=0).to_csv(TABLES_DIR / "phash_close_pairs_by_class.csv")
    save_figures(df, table, pairs); pairs = pairs[pairs["distance"] <= threshold]; df["group_id"] = make_groups(df, pairs)
    sizes = df.groupby("group_id").agg(size=("file", "size"), label=("label", "first"))
    summary = sizes.groupby("label")["size"].agg(images="sum", groups="size", largest="max")
    summary["in_groups_of_2_or_more"] = sizes[sizes["size"] > 1].groupby("label")["size"].sum(); summary = summary.reindex(CLASS_NAMES).fillna(0).astype(int)
    summary.loc["Total"] = [summary["images"].sum(), summary["groups"].sum(), summary["largest"].max(), summary["in_groups_of_2_or_more"].sum()]
    summary.insert(0, "threshold", threshold); summary.to_csv(TABLES_DIR / "duplicate_groups_summary.csv")
    make_splits(df); SPLITS_DIR.mkdir(parents=True, exist_ok=True); cols = {}
    for scheme in ["group_split", "random_split", "paper_split"]:
        prefix = scheme.replace("_split", "")
        for part in ["train", "val", "test"]:
            rows = df[df[scheme] == part]
            if len(rows): rows[["file", "label", "label_id", "binary_label"]].to_csv(SPLITS_DIR / f"{prefix}_{part}.csv", index=False); cols[f"{prefix}_{part}"] = rows["label"].value_counts()
    sc = pd.DataFrame(cols).reindex(CLASS_NAMES).fillna(0).astype(int); sc.loc["Total"] = sc.sum(); sc.index.name = "label"; sc.to_csv(TABLES_DIR / "split_counts.csv")
    leak = pd.DataFrame([leakage_row(df, s, pairs, threshold) for s in ["group_split", "random_split", "paper_split"]])
    leak[leak.columns[1:]] = leak[leak.columns[1:]].astype("Int64"); leak.to_csv(TABLES_DIR / "leakage_check.csv", index=False); print(leak.to_string(index=False))
    if leak.loc[0, "groups_crossing_parts"] != 0: raise SystemExit("group leakage detected")

if __name__ == "__main__": main()
