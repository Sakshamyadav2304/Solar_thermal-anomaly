# Regenerate result tables, charts, 36-image Grad-CAM grid, ONNX timing, and block diagrams from saved runs.
import argparse, json, platform, time, warnings
from pathlib import Path

import cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np, onnxruntime as ort, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

from train import (CLASS_NAMES, FIGURES_DIR, GAMMA, LRS, MODELS, PREP_METHODS, PREP_TASK, RAW_DIR, RUNS_DIR, SEEDS,
                   TABLES_DIR, TASKS, bench_name, best_lr, best_prep_method, compute_metrics, image_tensor, leak_models,
                   leak_name, load_trained, parse_size, prep_model, prep_name, read_image, read_metrics, short, tune_name)

REPRO = [("[1] gamma + CNN", "hwang_cnn_binary_paper_train_gamma_s42"), ("[1] CNN, no preprocessing", "hwang_cnn_binary_paper_train_none_s42"),
         ("[1] XGBoost, 5 statistics", "xgb_hwang_binary_paper_train_s42"), ("[2] MobileNetV2, ImageNet weights", "mobilenet_v2_binary_paper_train_none_pt_s42")]
CLASS12_MODELS, TASK_LABEL, BLUE, ORANGE, GREEN = ["efficientnet_b0", "timm:legacy_xception"], {"binary": "binary", "multi": "12-class"}, "#2a78d6", "#eb6834", "#1baf7a"
LAYER_OVERRIDES, OVERLAY_RGB, WARMUP, REPEATS = {"inception_v3": "Mixed_7c", "densenet121": "features", "squeezenet1_1": "features"}, np.array([0.92, 0.41, 0.20]), 20, 200
mean_sd = lambda v: (float(np.mean(v)), float(np.std(v, ddof=1)))
def save_fig(fig, name, **kw): fig.tight_layout(); fig.savefig(FIGURES_DIR / name, dpi=kw.pop("dpi", 150), **kw); plt.close(fig)
def tidy(ax): ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

def make_tables_and_charts():
    pd.DataFrame([{"method": m, "run_name": r, "train_acc_at_best": d["train_acc_at_best"], "val_accuracy": d["accuracy"], "val_macro_f1": d["macro_f1"], "val_auroc": d["auroc"]} for m, r in REPRO for d in [read_metrics(r)]]).to_csv(TABLES_DIR / "reproduction.csv", index=False)
    pd.DataFrame([{"model": short(m), "task": t, "lr": lr, "val_macro_f1": read_metrics(tune_name(m, t, lr))["macro_f1"], "chosen": lr == best_lr(m, t)} for m in MODELS for t in TASKS for lr in LRS]).to_csv(TABLES_DIR / "lr_tuning.csv", index=False)
    tables = {}
    for task in TASKS:
        rows = []
        for m in MODELS:
            va, te = [read_metrics(bench_name(m, task, s)) for s in SEEDS], [read_metrics(bench_name(m, task, s), test=True) for s in SEEDS]
            row = {"model": short(m), "params_M": round(va[0]["n_params"] / 1e6, 2), "best_lr": best_lr(m, task), "n_seeds": len(te)}
            for k in ["macro_f1", "accuracy", "anomaly_recall"]: row[f"test_{k}_mean"], row[f"test_{k}_sd"] = mean_sd([t[k] for t in te])
            row["val_macro_f1_mean"], row["val_macro_f1_sd"] = mean_sd([v["macro_f1"] for v in va])
            row["test_macro_f1_text"] = f"{row['test_macro_f1_mean']:.3f} ± {row['test_macro_f1_sd']:.3f}"; rows.append(row)
        tables[task] = pd.DataFrame(rows); tables[task].to_csv(TABLES_DIR / f"benchmark_{'binary' if task == 'binary' else 'multiclass'}.csv", index=False, encoding="utf-8-sig")

    x, w = np.arange(len(tables["binary"])), 0.38; fig, ax = plt.subplots(figsize=(10, 4.2))
    for k, (t, col) in enumerate([("binary", BLUE), ("multi", ORANGE)]):
        ax.bar(x + (k - 0.5) * w, tables[t]["test_macro_f1_mean"], w * 0.94, yerr=tables[t]["test_macro_f1_sd"], color=col, label=TASK_LABEL[t], capsize=3, error_kw={"elinewidth": 1})
    ax.set_xticks(x, list(tables["binary"]["model"]), rotation=30, ha="right"); ax.set_ylabel(f"test macro-F1 (mean ± SD, {len(SEEDS)} seeds)"); ax.set_ylim(0, 1); tidy(ax)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0)); ax.set_title("Fair benchmark on the locked group-aware test set", pad=24); save_fig(fig, "benchmark_macro_f1.png", bbox_inches="tight")

    rows = []
    for m in leak_models():
        mrows = []
        for key, proto, use_test in [("a_paper", "paper", False), ("b_random", "random", True), ("c_group", "group", True)]:
            found = [read_metrics(leak_name(m, proto, s), test=use_test) for s in SEEDS]
            row = {"model": short(m), "protocol": key, "scored_on": "test" if use_test else "val", "n_seeds": len(found)}
            for k in ["accuracy", "macro_f1", "anomaly_recall"]:
                vals = [f[k] for f in found]; row[f"{k}_mean"], row[f"{k}_sd"] = mean_sd(vals); row[f"{k}_per_seed"] = " ".join(f"{v:.4f}" for v in vals)
            mrows.append(row)
        for r in mrows: r["accuracy_change_vs_a"] = r["accuracy_mean"] - mrows[0]["accuracy_mean"]
        rows += mrows
    lt = pd.DataFrame(rows); lt.to_csv(TABLES_DIR / "leakage_study.csv", index=False, encoding="utf-8-sig")
    ms, x, w = list(dict.fromkeys(lt["model"])), np.arange(3), 0.26; fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k, (key, lbl) in enumerate([("a_paper", "(a) paper-style 80/20, val"), ("b_random", "(b) random 70/15/15, test"), ("c_group", "(c) group-aware 70/15/15, test")]):
        t = lt[lt["protocol"] == key]; bars = ax.bar(x + (k - 1) * w, t["accuracy_mean"], w * 0.94, yerr=t["accuracy_sd"], color=[BLUE, ORANGE, GREEN][k], label=lbl, capsize=3, error_kw={"elinewidth": 1})
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in t["accuracy_mean"]], padding=2, fontsize=7)
    ax.set_ylim(max(0.0, np.floor(np.min(lt["accuracy_mean"] - lt["accuracy_sd"]) * 20) / 20 - 0.05), 1.0); ax.set_xticks(x, ms); ax.set_ylabel(f"accuracy (mean ± SD, {len(SEEDS)} seeds)"); tidy(ax)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0)); ax.set_title("Leakage study, binary task: headline accuracy under three protocols", pad=24); save_fig(fig, "leakage_study.png", bbox_inches="tight")

    pm, chosen = prep_model(), best_prep_method(prep_model()); prows = []
    for method in PREP_METHODS:
        names = [prep_name(pm, method, s) for s in SEEDS]; va = [read_metrics(n) for n in names]
        row = {"model": short(pm), "task": PREP_TASK, "preprocess": method, "gamma": GAMMA if method == "gamma" else None, "n_seeds": len(va), "chosen_on_val": method == chosen}
        for k in ["macro_f1", "accuracy", "anomaly_recall"]: row[f"val_{k}_mean"], row[f"val_{k}_sd"] = mean_sd([m[k] for m in va])
        row["val_macro_f1_text"], row["val_macro_f1_per_seed"], row["runs"] = f"{row['val_macro_f1_mean']:.3f} ± {row['val_macro_f1_sd']:.3f}", " ".join(f"{m['macro_f1']:.4f}" for m in va), " ".join(names)
        te = read_metrics(names[0] if method == "none" else f"preptest_{short(pm)}_{PREP_TASK}_{method}_s42", test=True) if method == chosen else None
        for k in ["macro_f1", "accuracy", "anomaly_recall"]: row[f"test_{k}_seed42"] = te[k] if te else np.nan
        row["test_run"] = te["run_name"] if te else ""; prows.append(row)
    pd.DataFrame(prows).to_csv(TABLES_DIR / "preprocessing_comparison.csv", index=False, encoding="utf-8-sig")

    for model_name in CLASS12_MODELS:
        name, res, preds = short(model_name), [], []
        for s in SEEDS:
            df = pd.read_csv(RUNS_DIR / bench_name(model_name, "multi", s) / "test_predictions.csv")
            res.append(compute_metrics(df["true"], df["pred"], df[[f"prob_{c}" for c in CLASS_NAMES]].to_numpy(), CLASS_NAMES)); preds.append(df)
        all_p = pd.concat(preds, ignore_index=True)
        pd.DataFrame([{"class": c, "support": res[0]["per_class"][c]["support"], **{f"{k}_{fn}": v for k in ["precision", "recall", "f1"] for fn, v in zip(["mean", "sd"], mean_sd([r["per_class"][c][k] for r in res]))},
                       "f1_per_run": " ".join(f"{r['per_class'][c]['f1']:.4f}" for r in res)} for c in CLASS_NAMES]).to_csv(TABLES_DIR / f"class12_per_class_{name}_test.csv", index=False)
        cm = np.sum([r["confusion_matrix"] for r in res], axis=0); share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        pd.DataFrame(share, index=CLASS_NAMES, columns=CLASS_NAMES).round(4).to_csv(TABLES_DIR / f"class12_confusion_{name}_test.csv")
        fig, ax = plt.subplots(figsize=(8.5, 8)); ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(12):
            for j in range(12):
                if share[i, j] >= 0.005: ax.text(j, i, f"{share[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if share[i, j] > 0.5 else "black")
        ax.set_xticks(range(12), CLASS_NAMES, rotation=45, ha="right", fontsize=8); ax.set_yticks(range(12), CLASS_NAMES, fontsize=8)
        ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.set_title(f"{name}, test set, {len(SEEDS)} run(s) pooled; rows sum to 1", fontsize=9); save_fig(fig, f"class12_confusion_{name}_test.png")
        pairs = pd.DataFrame([{"true": t, "predicted": p, "true_id": i, "pred_id": j, "count": int(cm[i, j]), "share_of_true_class": cm[i, j] / cm[i].sum()}
                              for i, t in enumerate(CLASS_NAMES) for j, p in enumerate(CLASS_NAMES) if i != j and cm[i, j] > 0]).sort_values(["share_of_true_class", "count"], ascending=False).head(5).reset_index(drop=True)
        pairs.drop(columns=["true_id", "pred_id"]).assign(ranked_by="share").to_csv(TABLES_DIR / f"class12_confused_pairs_{name}_test.csv", index=False)
        fig, axes = plt.subplots(len(pairs), 4, figsize=(7.0, 2.0 * len(pairs)))
        for r, pair in pairs.iterrows():
            wrong = all_p[(all_p["true"] == pair["true_id"]) & (all_p["pred"] == pair["pred_id"])].drop_duplicates("file")
            chosen_ex = wrong.sample(min(4, len(wrong)), random_state=0)
            for c in range(4):
                axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
                if c < len(chosen_ex):
                    f = chosen_ex.iloc[c]["file"]; axes[r, c].imshow(cv2.imread(str(RAW_DIR / f), cv2.IMREAD_GRAYSCALE), cmap="gray", interpolation="nearest"); axes[r, c].set_title(f.split("/")[-1], fontsize=7)
            axes[r, 0].set_ylabel(f"{pair['true']}\n-> {pair['predicted']}\n({pair['count']} images)", fontsize=8)
        fig.suptitle(f"Misclassified test images of the {len(pairs)} most confused pairs, {name} (raw 24x40)", fontsize=9); save_fig(fig, f"class12_confused_examples_{name}_test.png")

    eff = pd.read_csv(TABLES_DIR / "efficiency.csv"); cmap = {m: [BLUE, ORANGE, GREEN][i] for i, m in enumerate(dict.fromkeys(eff["model"]))}
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for ax, task in zip(axes, TASKS):
        t = eff[eff["task"] == task]
        for _, r in t.iterrows():
            ax.errorbar(r["cpu_median_ms"], r["test_macro_f1"], xerr=[[0], [r["cpu_p95_ms"] - r["cpu_median_ms"]]], fmt="none", ecolor="#999999", elinewidth=1, capsize=3, zorder=1)
            ax.scatter(r["cpu_median_ms"], r["test_macro_f1"], s=r["onnx_mb"] * 12, color=cmap[r["model"]], alpha=0.75, edgecolors="white", linewidths=2, zorder=2)
            ax.annotate(f"{r['model']}\n{r['onnx_mb']:.0f} MB", (r["cpu_median_ms"], r["test_macro_f1"]), textcoords="offset points", xytext=(0, 14 + r["onnx_mb"] ** 0.5 * 1.6), ha="center", fontsize=8)
        pad = max(t["test_macro_f1"].max() - t["test_macro_f1"].min(), 0.01)
        ax.set_ylim(t["test_macro_f1"].min() - pad, t["test_macro_f1"].max() + 1.6 * pad); ax.set_xlim(0, t["cpu_p95_ms"].max() * 1.15)
        ax.set_title("Binary" if task == "binary" else "12-class"); ax.set_xlabel("CPU time per image, batch 1 (ms, median; bar to p95)"); ax.set_ylabel("test macro-F1 (seed-42 run)"); tidy(ax); ax.grid(alpha=0.3)
    fig.suptitle(f"Accuracy vs CPU inference time (ONNX Runtime); bubble area = model size\nmeasured on one laptop CPU ({eff['cpu'].iloc[0]}), times hold for this machine only", fontsize=10); save_fig(fig, "efficiency.png", bbox_inches="tight")

def default_layer(model, config):
    name = config["model"].replace("timm:", "")
    return LAYER_OVERRIDES[name] if name in LAYER_OVERRIDES else [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d) and not n.startswith(config["head"])][-1]

def gradcam(model, layer_name, img):
    saved = {}
    def keep(m, inp, out): saved["act"] = out; out.register_hook(lambda g: saved.update(grad=g)); return out.clone()
    h = model.get_submodule(layer_name).register_forward_hook(keep); model.zero_grad(); logits = model(img); h.remove()
    probs = torch.softmax(logits, dim=1)[0].detach(); pred = int(probs.argmax()); logits[0, pred].backward()
    cam = F.interpolate(F.relu((saved["grad"].mean(dim=(2, 3), keepdim=True) * saved["act"]).sum(dim=1, keepdim=True)), size=img.shape[2:], mode="bilinear", align_corners=False)[0, 0].detach()
    return (cam / cam.max() if cam.max() > 0 else cam).numpy(), probs.numpy(), pred

overlay = lambda gray, cam, strength=0.6: (1 - (strength * cam)[..., None]) * np.repeat(gray[..., None], 3, axis=2) + (strength * cam)[..., None] * OVERLAY_RGB

def gradcam_figure(run):
    model, cfg = load_trained(run); names, layer = cfg["class_names"], default_layer(model, cfg); preds = pd.read_csv(RUNS_DIR / run / "test_predictions.csv")
    ex = [{"class_id": k, "kind": kind, "slot": slot, "file": f} for k in range(len(names)) for kind, part, n in [("correct", preds[(preds["true"] == k) & (preds["pred"] == k)], 2), ("wrong", preds[(preds["true"] == k) & (preds["pred"] != k)], 1)] for slot, f in enumerate(part.sample(min(n, len(part)), random_state=0)["file"])]
    fig, axes = plt.subplots(3, len(names), figsize=(max(1.2 * len(names) + 0.6, 5.0), 6.85))
    for ax in axes.flat: ax.set_xticks([]); ax.set_yticks([])
    for k, n in enumerate(names): axes[0, k].set_title(n, fontsize=8, fontweight="bold", pad=14)
    for r in range(3): axes[r, 0].set_ylabel("correct" if r < 2 else "wrong", fontsize=9)
    for row in ex:
        heat, probs, pred = gradcam(model, layer, image_tensor(RAW_DIR / row["file"], cfg["size"], cfg["preprocess"]))
        ax = axes[row["slot"] if row["kind"] == "correct" else 2 + row["slot"], row["class_id"]]
        ax.imshow(overlay(read_image(RAW_DIR / row["file"], cfg["size"], "none"), heat)); ax.text(0.5, 1.02, f"{names[pred]} {probs[pred]:.2f}", transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5)
        row["true_name"], row["pred_name"], row["prob"], row["layer"] = names[row["class_id"]], names[pred], round(float(probs[pred]), 4), layer
    fig.suptitle(f"Grad-CAM, {run} (test set, layer {layer})\nabove each image: predicted class and probability\norange = regions that raised the predicted class", fontsize=8)
    save_fig(fig, f"gradcam_{run}.png"); pd.DataFrame(ex).drop(columns="class_id").to_csv(TABLES_DIR / f"gradcam_examples_{run}.csv", index=False)

def export_and_time(run, out_dir=None):
    model, cfg = load_trained(run); w, h = parse_size(cfg["size"]); img = torch.randn(1, 1, h, w, generator=torch.Generator().manual_seed(0))
    with torch.no_grad(): ref = model(img).numpy()
    onnx_path = (Path(out_dir) if out_dir else RUNS_DIR / run) / f"{run}.onnx"; onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); torch.onnx.export(model, img, onnx_path, dynamo=False, input_names=["image"], output_names=["logits"], opset_version=17)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]); feed = {"image": img.numpy()}
    diff = float(np.abs(sess.run(None, feed)[0] - ref).max())
    for _ in range(WARMUP): sess.run(None, feed)
    times = [(lambda t0: (sess.run(None, feed), (time.perf_counter() - t0) * 1000)[1])(time.perf_counter()) for _ in range(REPEATS)]
    va, te = json.loads((RUNS_DIR / run / "metrics.json").read_text()), json.loads((RUNS_DIR / run / "test_metrics.json").read_text())
    return {"run_name": run, "model": cfg["model"].replace("timm:", ""), "task": cfg["task"], "input": f"1x1x{h}x{w}", "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
            "onnx_mb": round(onnx_path.stat().st_size / 1e6, 2), "cpu_median_ms": round(np.median(times), 3), "cpu_p95_ms": round(np.percentile(times, 95), 3),
            "warmup": WARMUP, "repeats": REPEATS, "max_abs_diff_vs_torch": diff, "max_rel_diff_vs_torch": diff / max(float(np.abs(ref).max()), 1e-12), "val_macro_f1": va["macro_f1"], "test_macro_f1": te["macro_f1"]}

def draw_diagram(name, title, boxes, arrows, figsize):
    fig, ax = plt.subplots(figsize=figsize, facecolor="white"); ax.set_facecolor("white")
    for x, y, w, h, txt, fc in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14", fc=fc, ec="#334155", lw=1.2))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.5, color="#0f172a", linespacing=1.3)
    for (x1, y1), (x2, y2), lbl, pos in arrows:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5,head_width=3", color="#334155", lw=1.3, mutation_scale=1))
        if lbl: ax.text(pos[0], pos[1], lbl, ha="left", va="center", fontsize=7.5, color="#334155")
    xs = [x for x, _, w, _, _, _ in boxes for x in (x, x + w)]; ys = [y for _, y, _, h, _, _ in boxes for y in (y, y + h)]
    ax.set_xlim(min(xs) - 0.35, max(xs) + 0.35); ax.set_ylim(min(ys) - 0.35, max(ys) + 0.45); ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10, color="#0f172a"); fig.savefig(FIGURES_DIR / name, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)

def make_block_diagrams():
    G, B, O, E = "#eef1f5", "#e8f0fe", "#fdf1e6", "#e6f4ea"
    draw_diagram("block_system_architecture.png", "End-to-End PV Thermal Anomaly Detection Pipeline",
        [(0.0, 2.2, 2.3, 1.0, "InfraredSolarModules\n20,000 IR Images (24x40)", G), (2.8, 2.2, 2.3, 1.0, "Dataset Audit & 64-bit\npHash Grouping (d <= 4)", B),
         (5.6, 2.2, 2.3, 1.0, "Group-Aware Split\n70 / 15 / 15 (Test Locked)", B), (8.4, 2.2, 2.3, 1.0, "Resize 96x160, Normalize\n& Train Augmentation", B),
         (8.4, 0.2, 2.3, 1.0, "10-Model Training\nLR Search, 15 Ep, 3 Seeds", O), (5.6, 0.2, 2.3, 1.0, "Evaluation & Analysis\nMacro-F1, Recall, Leakage", E),
         (2.8, 0.2, 2.3, 1.0, "Grad-CAM & ONNX\nExport + CPU Timing", E), (0.0, 0.2, 2.3, 1.0, "Single-Image Demo\nTop-3 & Heat Map", G)],
        [((2.36, 2.7), (2.74, 2.7), "", None), ((5.16, 2.7), (5.54, 2.7), "", None), ((7.96, 2.7), (8.34, 2.7), "", None),
         ((9.55, 2.14), (9.55, 1.26), "", None), ((8.34, 0.7), (7.96, 0.7), "", None), ((5.54, 0.7), (5.16, 0.7), "", None), ((2.74, 0.7), (2.36, 0.7), "", None)], (10.5, 4.2))
    draw_diagram("block_data_split.png", "Data Preparation and Leakage-Aware Splitting",
        [(0.0, 0.4, 2.1, 1.1, "20,000 IR Images\n12 Classes (24x40)", G), (2.6, 0.4, 2.1, 1.1, "64-bit pHash\nHamming d <= 4", B),
         (5.2, 0.4, 2.1, 1.1, "Union-Find Groups\n19,855 Groups", B), (7.8, 0.4, 2.3, 1.1, "StratifiedGroupKFold\n20 Folds (Seed 42)", B),
         (10.6, 0.4, 2.4, 1.1, "70 / 15 / 15 Locked Split\n0 Crossing Groups", E)],
        [((2.16, 0.95), (2.54, 0.95), "", None), ((4.76, 0.95), (5.14, 0.95), "", None), ((7.36, 0.95), (7.74, 0.95), "", None), ((10.16, 0.95), (10.54, 0.95), "", None)], (10.5, 2.5))
    draw_diagram("block_training_loop.png", "Two-Stage Transfer Learning and Evaluation Protocol",
        [(0.0, 1.9, 2.3, 1.0, "1-Channel Adaptation\nSum RGB Conv Filters", B), (2.8, 1.9, 2.4, 1.0, "Stage 1: Frozen Backbone\nEpochs 1-3 (Head Only)", O),
         (5.7, 1.9, 2.5, 1.0, "Stage 2: Full Fine-Tuning\nEpochs 4-15 (All Layers)", O), (8.7, 1.9, 2.5, 1.0, "Early Stopping\nVal Macro-F1 (Patience 5)", E),
         (8.7, 0.1, 2.5, 0.95, "Locked Test Evaluation\nOne-Time Scoring", G), (3.4, 0.1, 4.2, 0.95, "Cosine LR Schedule & Class-Weighted Loss\nApplied Each Epoch", B)],
        [((2.36, 2.4), (2.74, 2.4), "", None), ((5.26, 2.4), (5.64, 2.4), "", None), ((8.26, 2.4), (8.64, 2.4), "", None),
         ((9.95, 1.84), (9.95, 1.11), "Final runs", (10.08, 1.48)), ((5.5, 1.11), (4.0, 1.84), "", None), ((5.5, 1.11), (6.95, 1.84), "", None)], (10.5, 3.6))
    draw_diagram("block_inference_deployment.png", "Single-Image Inference and Grad-CAM Pipeline",
        [(0.0, 0.9, 2.0, 1.0, "24x40 Grayscale\nIR Module Image", G), (2.5, 0.9, 2.3, 1.0, "Resize 96x160 &\nNormalize (0.449, 0.226)", B),
         (5.4, 1.6, 2.6, 1.0, "ONNX Runtime (CPU)\n~3.6 ms/image (Batch 1)", O), (5.4, 0.2, 2.6, 1.0, "PyTorch Last Conv Layer\nGrad-CAM Backprop", B),
         (8.6, 1.6, 2.4, 1.0, "Top-3 Predicted Classes\n& Probabilities", E), (8.6, 0.2, 2.4, 1.0, "Grad-CAM Heat Map\nOverlay on Module", E)],
        [((2.06, 1.4), (2.44, 1.4), "", None), ((4.86, 1.55), (5.34, 2.05), "", None), ((4.86, 1.25), (5.34, 0.75), "", None),
         ((8.06, 2.1), (8.54, 2.1), "", None), ((8.06, 0.7), (8.54, 0.7), "", None)], (10.5, 3.2))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gradcam"); p.add_argument("--onnx"); p.add_argument("--onnx_dir"); p.add_argument("--diagrams", action="store_true")
    args = p.parse_args()
    if args.diagrams: return make_block_diagrams()
    if args.gradcam: return gradcam_figure(args.gradcam)
    if args.onnx:
        import winreg
        cpu = winreg.QueryValueEx(winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"), "ProcessorNameString")[0].strip() if platform.system() == "Windows" else platform.processor()
        tbl = pd.DataFrame([export_and_time(r, args.onnx_dir) for r in args.onnx.split(",")]); tbl["cpu"], tbl["onnxruntime"] = cpu, ort.__version__
        return tbl.to_csv(TABLES_DIR / "efficiency.csv", index=False)
    make_tables_and_charts(); make_block_diagrams(); print(f"tables saved in {TABLES_DIR}, figures saved in {FIGURES_DIR}")

if __name__ == "__main__": main()
