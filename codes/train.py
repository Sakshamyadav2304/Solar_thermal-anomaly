# Shared helpers, PyTorch CNN training, XGBoost baseline, and benchmark stage runner.
import argparse, json, random, shutil, subprocess, sys, time
from collections import OrderedDict
from pathlib import Path

import cv2, numpy as np, pandas as pd, timm, torch, torch.nn as nn, torchvision, xgboost as xgb
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR, SPLITS_DIR, RUNS_DIR = ROOT / "data" / "raw" / "InfraredSolarModules", ROOT / "data" / "splits", ROOT / "runs"
TABLES_DIR, FIGURES_DIR = ROOT / "results" / "tables", ROOT / "results" / "figures"
CLASS_NAMES = ["No-Anomaly", "Cell", "Cell-Multi", "Cracking", "Diode", "Diode-Multi",
               "Offline-Module", "Hot-Spot", "Hot-Spot-Multi", "Shadowing", "Soiling", "Vegetation"]
BINARY_NAMES, GRAY_MEAN, GRAY_STD, GAMMA = ["No-Anomaly", "Anomaly"], 0.449, 0.226, 2.0
HEADS = {"alexnet": "classifier.6", "vgg11": "classifier.6", "resnet18": "fc", "densenet121": "classifier",
         "inception_v3": "fc", "mobilenet_v2": "classifier.1", "squeezenet1_1": "classifier.1", "efficientnet_b0": "classifier.1"}
PRETRAINED_MODELS = ["alexnet", "vgg11", "resnet18", "densenet121", "inception_v3", "mobilenet_v2", "timm:legacy_xception", "squeezenet1_1", "efficientnet_b0"]
MODELS, TASKS, LRS, SEEDS = ["small_cnn"] + PRETRAINED_MODELS, ["binary", "multi"], ["1e-3", "3e-4", "1e-4"], [42, 43, 44]
LEAK_SPLITS = {"paper": ("paper_train", "paper_val", None), "random": ("random_train", "random_val", "random_test")}
PREP_METHODS, PREP_TASK, STAGES = ["none", "gamma", "clahe"], "binary", ["tune", "final", "leakage", "preproc", "preproc_test"]

short = lambda n: n.replace("timm:", "")
tune_name = lambda m, t, lr: f"tune_{short(m)}_{t}_lr{lr}_s42"
bench_name = lambda m, t, s: f"bench_{short(m)}_{t}_s{s}"
leak_name = lambda m, p, s: bench_name(m, "binary", s) if p == "group" else f"leak_{short(m)}_{p}_s{s}"
prep_name = lambda m, pp, s: bench_name(m, PREP_TASK, s) if pp == "none" else f"prep_{short(m)}_{PREP_TASK}_{pp}_s{s}"

def load_metadata():
    meta = json.loads((RAW_DIR / "module_metadata.json").read_text())
    df = pd.DataFrame([{"image_id": int(k), "file": v["image_filepath"], "label": v["anomaly_class"]} for k, v in meta.items()]).sort_values("image_id").reset_index(drop=True)
    df["label_id"] = df["label"].map(CLASS_NAMES.index)
    df["binary_label"] = (df["label"] != "No-Anomaly").astype(int)
    return df

def load_split(name, limit=0):
    df = pd.read_csv(SPLITS_DIR / f"{name}.csv")
    return df.sample(n=limit, random_state=0) if limit else df

def parse_size(size):
    w, h = size.lower().split("x")
    return int(w), int(h)

def read_image(path, size="96x160", preprocess="none"):
    img = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), parse_size(size), interpolation=cv2.INTER_LINEAR)
    if preprocess == "gamma": return (img.astype(np.float32) / 255.0) ** GAMMA
    if preprocess == "clahe": img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(img)
    return img.astype(np.float32) / 255.0

def image_tensor(path, size, preprocess):
    return ((torch.from_numpy(read_image(path, size, preprocess)) - GRAY_MEAN) / GRAY_STD)[None, None]

class ThermalDataset(Dataset):
    def __init__(self, df, task, size="96x160", preprocess="none", augment=False):
        self.labels = df["binary_label" if task == "binary" else "label_id"].to_numpy()
        self.images = torch.from_numpy(np.stack([read_image(RAW_DIR / f, size, preprocess) for f in df["file"]])).unsqueeze(1)
        self.augment = v2.Compose([v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(), v2.RandomRotation(degrees=10), v2.ColorJitter(brightness=0.2)]) if augment else None

    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        img = self.augment(self.images[i]).clamp(0, 1) if self.augment else self.images[i]
        return (img - GRAY_MEAN) / GRAY_STD, int(self.labels[i])

def get_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available(): return torch.device("xpu")
    return torch.device("cpu")

def small_cnn(num_classes):
    layers, prev = [], 1
    for w in (32, 64, 128, 256):
        layers += [nn.Conv2d(prev, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        prev = w
    return nn.Sequential(OrderedDict(features=nn.Sequential(*layers), pool=nn.AdaptiveAvgPool2d(1), classifier=nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(prev, num_classes))))

def hwang_cnn(num_classes, height, width):
    layers, prev = [], 1
    for f in (32, 64, 128, 256, 512, 1024):
        layers += [nn.Conv2d(prev, f, 2, padding="same"), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        prev = f
    features = nn.Sequential(*layers)
    with torch.no_grad(): n_flat = features(torch.zeros(1, 1, height, width)).numel()
    return nn.Sequential(OrderedDict(features=features, classifier=nn.Sequential(nn.Flatten(), nn.Linear(n_flat, 256), nn.ReLU(inplace=True), nn.Linear(256, num_classes))))

def set_module(model, name, module):
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent), child, module)

def build_model(model_name, num_classes, pretrained=False, size="96x160"):
    w, h = parse_size(size)
    if model_name == "small_cnn": return small_cnn(num_classes), "classifier"
    if model_name == "hwang_cnn": return hwang_cnn(num_classes, h, w), "classifier"
    if model_name.startswith("timm:"):
        model = timm.create_model(model_name[5:], pretrained=pretrained, num_classes=num_classes, in_chans=1)
        head = model.get_classifier()
        return model, next(n for n, m in model.named_modules() if m is head)
    extra = {"aux_logits": pretrained, "init_weights": not pretrained} if model_name == "inception_v3" else {}
    model = getattr(torchvision.models, model_name)(weights="DEFAULT" if pretrained else None, **extra)
    if model_name == "inception_v3": model.aux_logits, model.AuxLogits, model.transform_input = False, None, False
    name, conv = next((n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d))
    new_conv = nn.Conv2d(1, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, conv.dilation, conv.groups, bias=conv.bias is not None)
    with torch.no_grad():
        new_conv.weight.copy_(conv.weight.sum(dim=1, keepdim=True))
        if conv.bias is not None: new_conv.bias.copy_(conv.bias)
    set_module(model, name, new_conv)
    head_name = HEADS[model_name]; old = model.get_submodule(head_name)
    set_module(model, head_name, nn.Linear(old.in_features, num_classes) if isinstance(old, nn.Linear) else nn.Conv2d(old.in_channels, num_classes, kernel_size=1))
    return model, head_name

def load_trained(run_name):
    run_dir = RUNS_DIR / run_name; config = json.loads((run_dir / "config.json").read_text())
    model, _ = build_model(config["model"], config["num_classes"], size=config["size"])
    model.load_state_dict(torch.load(run_dir / "checkpoints" / "best.pt", map_location="cpu"))
    return model.eval(), config

def class_weights(labels, num_classes):
    counts = np.bincount(labels, minlength=num_classes)
    return len(labels) / (num_classes * np.maximum(counts, 1))

def compute_metrics(y_true, y_pred, probs, class_names):
    y_true, y_pred, probs, labels = np.asarray(y_true), np.asarray(y_pred), np.asarray(probs), list(range(len(class_names)))
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    auroc = (roc_auc_score(y_true, probs[:, 1]) if len(class_names) == 2 else roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=labels)) if len(np.unique(y_true)) == len(class_names) else float("nan")
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            "anomaly_recall": float(np.mean(y_pred[y_true != 0] != 0)), "auroc": float(auroc),
            "per_class": {n: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)} for n, p, r, f, s in zip(class_names, prec, rec, f1, sup)},
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()}

def save_predictions(df, y, probs, class_names, path):
    out = pd.DataFrame({"file": df["file"].to_numpy(), "true": y, "pred": probs.argmax(1)})
    for k, name in enumerate(class_names): out[f"prob_{name}"] = probs[:, k].round(6)
    out.to_csv(path, index=False)

def read_metrics(run_name, test=False):
    path = RUNS_DIR / run_name / ("test_metrics.json" if test else "metrics.json")
    if not path.exists(): raise SystemExit(f"missing run: {run_name}")
    return json.loads(path.read_text())

best_lr = lambda m, t: max(LRS, key=lambda lr: read_metrics(tune_name(m, t, lr))["macro_f1"])
leak_models = lambda: ["small_cnn", "mobilenet_v2", max([m for m in PRETRAINED_MODELS if m != "mobilenet_v2"], key=lambda m: np.mean([read_metrics(bench_name(m, "binary", s))["macro_f1"] for s in SEEDS]))]
prep_model = lambda: max([m for m in MODELS if m != "timm:legacy_xception"], key=lambda m: read_metrics(tune_name(m, PREP_TASK, best_lr(m, PREP_TASK)))["macro_f1"])
best_prep_method = lambda m: max(PREP_METHODS, key=lambda k: np.mean([read_metrics(prep_name(m, k, s))["macro_f1"] for s in SEEDS]))

def hwang_features(img):
    v = np.sort(img.ravel())[::-1]; top = lambda f: v[:max(1, int(round(f * len(v))))]
    top2, top10 = top(0.02), top(0.10)
    return [v[0] - v[-1], v[0] - np.median(v), top(0.30).std(), top(0.01).mean() - v.mean(), top2.mean() - top10[len(top2):].mean()]

def run_xgb(args, class_names):
    run_dir, n_cls = Path(args.runs_dir) / args.run_name, len(class_names); (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    feats = lambda name: (lambda df: (df, np.array([hwang_features(cv2.imread(str(RAW_DIR / f), cv2.IMREAD_GRAYSCALE).astype(np.float64)) for f in df["file"]], dtype=np.float32), df["binary_label" if args.task == "binary" else "label_id"].to_numpy()))(load_split(name, args.limit))
    train_df, x_tr, y_tr = feats(args.train_split); val_df, x_va, y_va = feats(args.val_split)
    model = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method="hist", early_stopping_rounds=50, n_jobs=-1, random_state=args.seed, objective="binary:logistic" if n_cls == 2 else "multi:softprob", eval_metric="logloss" if n_cls == 2 else "mlogloss")
    model.fit(x_tr, y_tr, sample_weight=class_weights(y_tr, n_cls)[y_tr], eval_set=[(x_va, y_va)], verbose=False)
    model.save_model(run_dir / "checkpoints" / "model.json"); (run_dir / "config.json").write_text(json.dumps(vars(args) | {"model": "xgboost_hwang", "class_names": class_names}, indent=2))
    p_va = model.predict_proba(x_va); save_predictions(val_df, y_va, p_va, class_names, run_dir / "val_predictions.csv")
    val = compute_metrics(y_va, p_va.argmax(1), p_va, class_names)
    (run_dir / "metrics.json").write_text(json.dumps({"run_name": args.run_name, "split": "val", "best_iteration": int(model.best_iteration), "train_acc_at_best": float((model.predict_proba(x_tr).argmax(1) == y_tr).mean())} | val, indent=2))
    if args.eval_test:
        test_df, x_te, y_te = feats(args.test_split); p_te = model.predict_proba(x_te); save_predictions(test_df, y_te, p_te, class_names, run_dir / "test_predictions.csv")
        (run_dir / "test_metrics.json").write_text(json.dumps({"run_name": args.run_name, "split": args.test_split} | compute_metrics(y_te, p_te.argmax(1), p_te, class_names), indent=2))

def predict_loader(model, loader, device):
    model.eval(); ys, ps = [], []
    with torch.no_grad():
        for x, y in loader: ps.append(torch.softmax(model(x.to(device)), dim=1).cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()

def run_cnn(args, class_names):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device, n_cls, run_dir = get_device(), len(class_names), Path(args.runs_dir) / args.run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    train_df, val_df = load_split(args.train_split, args.limit), load_split(args.val_split, args.limit)
    train_ds = ThermalDataset(train_df, args.task, args.size, args.preprocess, augment=not args.paper_setup)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    val_dl = DataLoader(ThermalDataset(val_df, args.task, args.size, args.preprocess), batch_size=256)
    model, head_name = build_model(args.model, n_cls, args.pretrained, args.size); model = model.to(device)
    head_params = {f"{head_name}.{n}" for n, _ in model.get_submodule(head_name).named_parameters()}
    weights = torch.ones(n_cls) if args.paper_setup else torch.tensor(class_weights(train_ds.labels, n_cls), dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr) if args.paper_setup else torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = None if args.paper_setup else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn, n_params = nn.CrossEntropyLoss(weight=weights.to(device)), sum(p.numel() for p in model.parameters())
    (run_dir / "config.json").write_text(json.dumps(vars(args) | {"device": str(device), "num_classes": n_cls, "class_names": class_names, "n_params": n_params, "head": head_name}, indent=2))
    best, best_ep, bad, hist, t_start, min_delta = None, 0, 0, [], time.time(), (0.01 if args.early_stop_on == "val_loss" else 0.0)
    for ep in range(1, args.epochs + 1):
        frozen = args.two_stage and ep <= 3
        for n, p in model.named_parameters(): p.requires_grad = not frozen or n in head_params
        t0, tot, corr, seen = time.time(), 0.0, 0, 0; model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device); opt.zero_grad(); logits = model(x); loss = loss_fn(logits, y); loss.backward(); opt.step()
            tot += loss.item() * len(y); corr += (logits.argmax(1) == y).sum().item(); seen += len(y)
        y_va, p_va = predict_loader(model, val_dl, device); val = compute_metrics(y_va, p_va.argmax(1), p_va, class_names)
        v_loss = float(-np.log(np.clip(p_va[np.arange(len(y_va)), y_va], 1e-7, 1.0)).mean())
        if sched: sched.step()
        hist.append({"epoch": ep, "stage": "head_only" if frozen else "full", "lr": opt.param_groups[0]["lr"], "train_loss": tot / seen, "train_acc": corr / seen, "val_loss": v_loss, "val_acc": val["accuracy"], "val_macro_f1": val["macro_f1"], "seconds": time.time() - t0})
        pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
        score = val["macro_f1"] if args.early_stop_on == "macro_f1" else -v_loss
        if best is None or score > best + min_delta: best, best_ep, bad = score, ep, 0; torch.save(model.state_dict(), run_dir / "checkpoints" / "best.pt")
        else:
            bad += 1
            if bad >= args.patience: break
    model.load_state_dict(torch.load(run_dir / "checkpoints" / "best.pt", map_location=device))
    y_va, p_va = predict_loader(model, val_dl, device); save_predictions(val_df, y_va, p_va, class_names, run_dir / "val_predictions.csv")
    val = compute_metrics(y_va, p_va.argmax(1), p_va, class_names)
    (run_dir / "metrics.json").write_text(json.dumps({"run_name": args.run_name, "split": "val", "best_epoch": best_ep, "epochs_run": len(hist), "train_acc_at_best": hist[best_ep - 1]["train_acc"], "train_seconds": round(time.time() - t_start, 1), "n_params": n_params} | val, indent=2))
    if args.eval_test:
        test_df = load_split(args.test_split, args.limit); y_te, p_te = predict_loader(model, DataLoader(ThermalDataset(test_df, args.task, args.size, args.preprocess), batch_size=256), device)
        save_predictions(test_df, y_te, p_te, class_names, run_dir / "test_predictions.csv")
        (run_dir / "test_metrics.json").write_text(json.dumps({"run_name": args.run_name, "split": args.test_split, "best_epoch": best_ep} | compute_metrics(y_te, p_te.argmax(1), p_te, class_names), indent=2))

def run_stages(stages_arg):
    t_args = lambda m, task, lr, seed, tr="group_train", va="group_val", te=None, pp="none": ["--model", m, "--task", task, "--lr", lr, "--seed", str(seed), "--train_split", tr, "--val_split", va, "--preprocess", pp] + (["--pretrained", "--two_stage"] if m in PRETRAINED_MODELS else []) + (["--eval_test", "--test_split", te] if te else [])
    for stage in stages_arg.split(","):
        runs = []
        if stage == "tune": runs = [(tune_name(m, t, lr), t_args(m, t, lr, 42)) for m in MODELS for t in TASKS for lr in LRS]
        elif stage == "final": runs = [(bench_name(m, t, s), t_args(m, t, best_lr(m, t), s, te="group_test")) for m in MODELS for t in TASKS for s in SEEDS]
        elif stage == "leakage": runs = [(leak_name(m, p, s), t_args(m, "binary", best_lr(m, "binary"), s, tr, va, te)) for m in leak_models() for p, (tr, va, te) in LEAK_SPLITS.items() for s in SEEDS]
        elif stage == "preproc": runs = [(prep_name(prep_model(), pp, s), t_args(prep_model(), PREP_TASK, best_lr(prep_model(), PREP_TASK), s, pp=pp)) for pp in PREP_METHODS[1:] for s in SEEDS]
        elif stage == "preproc_test" and best_prep_method(prep_model()) != "none":
            m, pp = prep_model(), best_prep_method(prep_model())
            runs = [(f"preptest_{short(m)}_{PREP_TASK}_{pp}_s42", t_args(m, PREP_TASK, best_lr(m, PREP_TASK), 42, te="group_test", pp=pp))]
        for name, args in runs:
            folder = RUNS_DIR / name
            if (folder / "metrics.json").exists() and ("--eval_test" not in args or (folder / "test_metrics.json").exists()): continue
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / "train_log.txt", "w") as log:
                res = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), *args, "--run_name", name], stdout=log, stderr=subprocess.STDOUT)
            if res.returncode == 0 and stage in ("tune", "leakage", "preproc"): shutil.rmtree(folder / "checkpoints", ignore_errors=True)

def main():
    p = argparse.ArgumentParser()
    for name, kw in [("--stage", {}), ("--model", {"default": "small_cnn"}), ("--task", {"choices": ["binary", "multi"], "default": "binary"}),
                     ("--train_split", {"default": "group_train"}), ("--val_split", {"default": "group_val"}), ("--test_split", {"default": "group_test"}),
                     ("--eval_test", {"action": "store_true"}), ("--seed", {"type": int, "default": 42}), ("--epochs", {"type": int, "default": 15}),
                     ("--patience", {"type": int, "default": 5}), ("--batch_size", {"type": int, "default": 64}), ("--lr", {"type": float, "default": 1e-3}),
                     ("--size", {"default": "96x160"}), ("--preprocess", {"choices": ["none", "gamma", "clahe"], "default": "none"}),
                     ("--pretrained", {"action": "store_true"}), ("--two_stage", {"action": "store_true"}), ("--paper_setup", {"action": "store_true"}),
                     ("--early_stop_on", {"choices": ["macro_f1", "val_loss"], "default": "macro_f1"}), ("--run_name", {"default": ""}),
                     ("--runs_dir", {"default": str(RUNS_DIR)}), ("--limit", {"type": int, "default": 0})]: p.add_argument(name, **kw)
    args = p.parse_args()
    if args.stage: return run_stages(args.stage)
    if not args.run_name: raise SystemExit("--run_name or --stage is required")
    names = BINARY_NAMES if args.task == "binary" else CLASS_NAMES
    run_xgb(args, names) if args.model == "xgb_hwang" else run_cnn(args, names)
if __name__ == "__main__": main()
