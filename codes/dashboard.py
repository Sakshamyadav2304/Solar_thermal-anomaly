# Viva demo dashboard for Solar Panel Defect and Thermal Anomaly Detection.
# Run: streamlit run codes/dashboard.py
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "InfraredSolarModules"
SPLITS_DIR = ROOT / "data" / "splits"
RUNS_DIR = ROOT / "runs"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"

CLASS_NAMES = [
    "No-Anomaly", "Cell", "Cell-Multi", "Cracking", "Diode", "Diode-Multi",
    "Offline-Module", "Hot-Spot", "Hot-Spot-Multi", "Shadowing", "Soiling", "Vegetation",
]
GRAY_MEAN, GRAY_STD = 0.449, 0.226

TOP3_MODELS = [
    ("EfficientNet-B0 (Recommended)", "efficientnet_b0", "EfficientNet-B0"),
    ("Xception", "legacy_xception", "Xception"),
    ("DenseNet-121", "densenet121", "DenseNet-121"),
]
MODEL_META = {label: (slug, short_name) for label, slug, short_name in TOP3_MODELS}

MODEL_DISPLAY = {
    "small_cnn": "Small CNN",
    "alexnet": "AlexNet",
    "vgg11": "VGG11",
    "resnet18": "ResNet18",
    "densenet121": "DenseNet-121",
    "inception_v3": "Inception V3",
    "mobilenet_v2": "MobileNetV2",
    "legacy_xception": "Xception",
    "squeezenet1_1": "SqueezeNet 1.1",
    "efficientnet_b0": "EfficientNet-B0",
}
TASK_DISPLAY = {"binary": "Binary", "multi": "12-Class"}
SPLIT_DISPLAY = {"group": "Group-Aware 70/15/15", "random": "Random 70/15/15", "paper": "Paper-Style 80/20"}

DEFECT_DETAILS = {
    "No-Anomaly": ("No Defect Detected", "Module shows a uniform thermal profile with no fault.", "No maintenance required."),
    "Cell": ("Cell Defect", "Single solar cell is warmer than surrounding cells.", "Inspect the overheated cell for physical damage or solder fatigue."),
    "Cell-Multi": ("Multi-Cell Defect", "Multiple cells show elevated temperature across the module.", "Inspect module string for cell mismatch or cracked cells."),
    "Cracking": ("Cell Cracking", "Cracked cell structure causing localized heating along current paths.", "Inspect module glass and cells for micro-cracks or impact damage."),
    "Diode": ("Diode Fault", "One bypass diode has activated, heating a vertical substring.", "Check bypass diode and junction box."),
    "Diode-Multi": ("Multi-Diode Fault", "Multiple bypass diodes have failed, heating wide module sections.", "Inspect junction box and replace shorted or open bypass diodes."),
    "Offline-Module": ("Offline Module", "Entire module is open-circuit or disconnected and uniformly warm.", "Check string wiring, fuses, and inverter connection."),
    "Hot-Spot": ("Hot-Spot", "Sharp localized high-temperature spot on the module.", "Inspect overheated region for shunting or cell damage."),
    "Hot-Spot-Multi": ("Multi Hot-Spot", "Multiple localized hot spots across the module surface.", "Inspect affected regions for shunting, delamination, or cracks."),
    "Shadowing": ("Shadowing", "Partial external shading causing uneven module heating.", "Check nearby poles, structures, or adjacent rows casting shade."),
    "Soiling": ("Soiling", "Dirt or dust buildup trapping heat on the module surface.", "Schedule panel surface cleaning."),
    "Vegetation": ("Vegetation Shading", "Plant growth obstructing irradiance along the module edge.", "Clear nearby vegetation casting shade on the panel."),
}


@st.cache_data
def load_table(name):
    return pd.read_csv(TABLES_DIR / name, encoding="utf-8-sig")


@st.cache_data
def load_test_split():
    return pd.read_csv(SPLITS_DIR / "group_test.csv")


@st.cache_data
def benchmark_f1_lookup():
    df = load_table("benchmark_multiclass.csv").set_index("model")
    return {slug: df.loc[slug, "test_macro_f1_text"] for _, slug, _ in TOP3_MODELS if slug in df.index}


@st.cache_resource
def load_run(run):
    # Lazy-load heavy ML libraries only when inference actually runs.
    import json
    import onnxruntime as ort
    import torch
    import torch.nn as nn

    run_dir = RUNS_DIR / run
    config = json.loads((run_dir / "config.json").read_text())
    m_name, n_cls = config["model"], config["num_classes"]

    if m_name.startswith("timm:"):
        import timm
        model = timm.create_model(m_name[5:], pretrained=False, num_classes=n_cls, in_chans=1)
        head = model.get_classifier()
        head_name = next(n for n, m in model.named_modules() if m is head)
    else:
        import torchvision.models as tv_models
        heads = {"densenet121": "classifier", "efficientnet_b0": "classifier.1"}
        model = getattr(tv_models, m_name)(weights=None)
        conv_name, conv = next((n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d))
        new_conv = nn.Conv2d(1, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, conv.dilation, conv.groups, bias=conv.bias is not None)
        p, _, c = conv_name.rpartition(".")
        setattr(model.get_submodule(p) if p else model, c, new_conv)
        head_name = heads[m_name]
        old = model.get_submodule(head_name)
        hp, _, hc = head_name.rpartition(".")
        setattr(model.get_submodule(hp) if hp else model, hc, nn.Linear(old.in_features, n_cls))

    model.load_state_dict(torch.load(run_dir / "checkpoints" / "best.pt", map_location="cpu"))
    model.eval()
    target_layer = "features" if m_name == "densenet121" else [
        n for n, m in model.named_modules() if isinstance(m, nn.Conv2d) and not n.startswith(head_name)
    ][-1]
    onnx_path = run_dir / f"{run}.onnx"
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    return model, config, target_layer, session, onnx_path.stat().st_size / 1e6


def prepare_input(raw_bytes, size="96x160"):
    import cv2

    w, h = [int(v) for v in size.lower().split("x")]
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    raw_gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if raw_gray is None:
        raw_gray = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("L"), dtype=np.uint8)
    orig_h, orig_w = raw_gray.shape
    gray_orig_norm = raw_gray.astype(np.float32) / 255.0
    gray_resized = cv2.resize(raw_gray, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    tensor_np = ((gray_resized - GRAY_MEAN) / GRAY_STD)[None, None]
    return raw_gray, (orig_w, orig_h), gray_orig_norm, gray_resized, tensor_np


def run_model_on_item(slug, item):
    import cv2
    import torch
    import torch.nn.functional as F

    run = f"bench_{slug}_multi_s42"
    model, config, layer_name, session, onnx_mb = load_run(run)
    saved = {}

    def keep(m, inp, out):
        saved["act"] = out
        out.register_hook(lambda g: saved.update(grad=g))
        return out.clone()

    h = model.get_submodule(layer_name).register_forward_hook(keep)
    model.zero_grad()
    x = torch.from_numpy(item["tensor_np"])
    logits_t = model(x)
    h.remove()
    logits_t[0, int(logits_t.argmax(1))].backward()
    cam = F.interpolate(F.relu((saved["grad"].mean(dim=(2, 3), keepdim=True) * saved["act"]).sum(dim=1, keepdim=True)), size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0].detach()
    heat = (cam / cam.max() if cam.max() > 0 else cam).numpy()

    if item["is_external"]:
        orig_w, orig_h = item["orig_size"]
        heat_disp = cv2.resize(heat, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        base_gray = item["gray_orig_norm"]
    else:
        heat_disp = heat
        base_gray = item["gray_resized"]

    a = (0.6 * heat_disp)[..., None]
    cam_rgb = np.clip((1.0 - a) * np.repeat(base_gray[..., None], 3, axis=2) + a * np.array([0.92, 0.41, 0.20]), 0.0, 1.0)

    feed = {"image": item["tensor_np"]}
    session.run(None, feed)
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        logits = session.run(None, feed)[0][0]
        times.append((time.perf_counter() - t0) * 1000.0)

    probs = np.exp(logits - logits.max())
    probs = probs / probs.sum()
    names = config["class_names"]
    order = probs.argsort()[::-1]
    raw_pred = names[order[0]]
    defect_name, desc, action = DEFECT_DETAILS[raw_pred]
    return {
        "raw_pred": raw_pred,
        "status": "Healthy" if raw_pred == "No-Anomaly" else "Defective",
        "defect_type": defect_name,
        "desc": desc,
        "action": action,
        "conf": float(probs[order[0]]),
        "probs": probs,
        "names": names,
        "order": order,
        "cam_rgb": cam_rgb,
        "cpu_ms": float(np.median(times)),
        "onnx_mb": onnx_mb,
    }


def render_single_view(item, res, short_name):
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Panel Status", res["status"])
    m2.metric("Defect Type", res["raw_pred"])
    m3.metric("Confidence", f"{res['conf'] * 100:.1f}%")
    m4.metric("CPU Time", f"{res['cpu_ms']:.2f} ms")

    st.markdown(f"**Defect:** {res['desc']}  \n**Recommended Action:** {res['action']}")

    if item["true_class"] is not None:
        match_str = "Match" if res["raw_pred"] == item["true_class"] else "Mismatch"
        st.caption(f"Ground Truth: {item['true_class']} - {match_str}")

    col_in, col_cam = st.columns(2)
    orig_w, orig_h = item["orig_size"]
    in_img = item["raw_gray"] if item["is_external"] else item["gray_resized"]
    in_cap = f"Original Input ({orig_w}x{orig_h})" if item["is_external"] else f"Input 96x160 (raw {orig_w}x{orig_h})"
    col_in.image(in_img, caption=in_cap, width=220, clamp=True)
    col_cam.image(res["cam_rgb"], caption=f"{short_name} Grad-CAM", width=220, clamp=True)

    with st.expander("View Class Probabilities"):
        prob_df = pd.DataFrame({
            "Class": [DEFECT_DETAILS[res["names"][k]][0] if res["names"][k] == "No-Anomaly" else res["names"][k] for k in res["order"]],
            "Probability": [f"{res['probs'][k] * 100:.1f}%" for k in res["order"]],
        })
        st.dataframe(prob_df, hide_index=True, width="stretch")


def render_top3_comparison(items, inspected_idx, compare_single_cache, input_mode):
    f1_map = benchmark_f1_lookup()
    all_agree = True
    comp_results = {}

    for _, slug, short_name in TOP3_MODELS:
        per_item = []
        for idx, item in enumerate(items):
            key = (idx, slug)
            out = compare_single_cache[key] if key in compare_single_cache else run_model_on_item(slug, item)
            per_item.append(out)
        comp_results[short_name] = per_item

    for idx in range(len(items)):
        preds_i = {comp_results[short_name][idx]["raw_pred"] for _, _, short_name in TOP3_MODELS}
        if len(preds_i) > 1:
            all_agree = False
            break

    rows = []
    for _, slug, short_name in TOP3_MODELS:
        insp_out = comp_results[short_name][inspected_idx]
        avg_ms = float(np.mean([r["cpu_ms"] for r in comp_results[short_name]]))
        rows.append({
            "Model": short_name,
            "Prediction": insp_out["defect_type"],
            "Confidence": f"{insp_out['conf'] * 100:.1f}%",
            "Live CPU Time (ms)": f"{avg_ms:.2f}",
            "ONNX Size (MB)": f"{insp_out['onnx_mb']:.2f}",
            "Test-Set 12-Class F1": f1_map.get(slug, "—"),
        })

    st.subheader("Top 3 Model Comparison")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    if len(items) == 1:
        g_cols = st.columns(3)
        for g_col, (_, _, short_name) in zip(g_cols, TOP3_MODELS):
            r = comp_results[short_name][0]
            g_col.image(r["cam_rgb"], caption=f"{short_name}: {r['defect_type']} ({r['conf'] * 100:.1f}%)", width=180, clamp=True)

    fastest_name = min(TOP3_MODELS, key=lambda m: float(np.mean([r["cpu_ms"] for r in comp_results[m[2]]])))[2]
    scope = "the selected image" if input_mode == "Test Set Sample" else "the uploaded image(s)"
    agree_msg = f"All 3 models agree on {scope}." if all_agree else f"The 3 models disagree on {scope}."
    st.markdown(
        f"**Recommended Model:** {agree_msg} Fastest on CPU right now: **{fastest_name}**. "
        "**EfficientNet-B0** is the best overall choice across the project, achieving the highest 12-class test macro-F1 "
        "(0.687), smallest ONNX file (16.03 MB binary / 16.08 MB 12-class), and fastest CPU latency (3.66 ms binary / 3.58 ms 12-class)."
    )


def fault_detection_tab(model_label, input_mode, uploaded_files, selected_cls, selected_file, compare_top3):
    slug, short_name = MODEL_META[model_label]

    items = []
    if input_mode == "Test Set Sample":
        raw_bytes = (RAW_DIR / selected_file).read_bytes()
        try:
            raw_gray, orig_size, gray_orig_norm, gray_resized, tensor_np = prepare_input(raw_bytes)
        except Exception:
            st.error("Could not decode the selected test image.")
            return
        items.append({
            "name": Path(selected_file).name,
            "raw_gray": raw_gray,
            "orig_size": orig_size,
            "gray_orig_norm": gray_orig_norm,
            "gray_resized": gray_resized,
            "tensor_np": tensor_np,
            "true_class": selected_cls,
            "is_external": False,
        })
    else:
        if not uploaded_files:
            st.info("Upload one or more thermal images in the sidebar, or switch Input Mode to 'Test Set Sample'.")
            return
        for uf in uploaded_files:
            try:
                raw_gray, orig_size, gray_orig_norm, gray_resized, tensor_np = prepare_input(uf.getvalue())
                items.append({
                    "name": uf.name,
                    "raw_gray": raw_gray,
                    "orig_size": orig_size,
                    "gray_orig_norm": gray_orig_norm,
                    "gray_resized": gray_resized,
                    "tensor_np": tensor_np,
                    "true_class": None,
                    "is_external": True,
                })
            except Exception:
                st.error(f"Could not decode '{uf.name}' as an image.")
        if not items:
            return

    primary_results = [run_model_on_item(slug, it) for it in items]
    cache_map = {(idx, slug): primary_results[idx] for idx in range(len(items))}

    if len(items) == 1:
        render_single_view(items[0], primary_results[0], short_name)
        inspected_idx = 0
    else:
        n_total = len(items)
        n_def = sum(1 for r in primary_results if r["status"] == "Defective")
        n_healthy = n_total - n_def
        avg_ms = float(np.mean([r["cpu_ms"] for r in primary_results]))

        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Total Images", f"{n_total}")
        b2.metric("Defective Panels", f"{n_def}")
        b3.metric("Healthy Panels", f"{n_healthy}")
        b4.metric("Avg CPU Time", f"{avg_ms:.2f} ms")

        batch_rows = [{
            "Image": it["name"],
            "Status": r["status"],
            "Defect Type": r["defect_type"],
            "Confidence": f"{r['conf'] * 100:.1f}%",
            "CPU Time (ms)": f"{r['cpu_ms']:.2f}",
        } for it, r in zip(items, primary_results)]
        st.dataframe(pd.DataFrame(batch_rows), hide_index=True, width="stretch")

        inspected_idx = st.selectbox("Inspect Image", list(range(len(items))), format_func=lambda i: items[i]["name"])
        render_single_view(items[inspected_idx], primary_results[inspected_idx], short_name)

    if compare_top3:
        render_top3_comparison(items, inspected_idx, cache_map, input_mode)


def show_clean_table(name, columns):
    df = load_table(name)[list(columns)].rename(columns=columns).round(4)
    if "Model" in df.columns:
        df["Model"] = df["Model"].map(lambda m: MODEL_DISPLAY.get(m, m))
    if "Task" in df.columns:
        df["Task"] = df["Task"].map(lambda t: TASK_DISPLAY.get(t, t))
    st.dataframe(df, hide_index=True, width="stretch")


def model_comparison_tab():
    k1, k2, k3, k4 = st.columns([1.4, 1.1, 0.8, 0.8])
    k1.metric("Best Overall", "EfficientNet-B0")
    k2.metric("Test F1 (12-Class / Binary)", "0.687 / 0.951")
    k3.metric("ONNX Size", "16.03 MB")
    k4.metric("CPU Latency", "3.66 ms")

    st.subheader("10-Model Fair Benchmark (Locked Test Set, 3 Seeds)")
    st.image(str(FIGURES_DIR / "benchmark_macro_f1.png"), width=680)
    task_view = st.radio("Benchmark Table", ["Binary", "12-Class"], horizontal=True)
    csv_name = "benchmark_binary.csv" if task_view == "Binary" else "benchmark_multiclass.csv"
    show_clean_table(csv_name, {
        "model": "Model",
        "params_M": "Params (M)",
        "best_lr": "Best LR",
        "test_macro_f1_text": "Test Macro-F1",
        "test_accuracy_mean": "Test Accuracy",
        "test_anomaly_recall_mean": "Anomaly Recall",
        "val_macro_f1_mean": "Val Macro-F1",
    })

    st.subheader("Edge Deployment & ONNX CPU Speed")
    st.image(str(FIGURES_DIR / "efficiency.png"), width=680)
    show_clean_table("efficiency.csv", {
        "model": "Model",
        "task": "Task",
        "params_M": "Params (M)",
        "onnx_mb": "ONNX Size (MB)",
        "cpu_median_ms": "CPU Median (ms)",
        "cpu_p95_ms": "CPU p95 (ms)",
        "test_macro_f1": "Test Macro-F1 (Seed 42)",
    })


def dataset_system_tab():
    st.subheader("System Architecture")
    st.image(str(FIGURES_DIR / "block_system_architecture.png"), width=700)

    st.subheader("Dataset Class Distribution (20,000 IR Images)")
    st.image(str(FIGURES_DIR / "class_counts.png"), width=620)

    st.subheader("12-Class Confusion Matrix & Top-5 Confused Pairs (EfficientNet-B0)")
    c_cm, c_pairs = st.columns([1.2, 1])
    c_cm.image(str(FIGURES_DIR / "class12_confusion_efficientnet_b0_test.png"), width=520)
    with c_pairs:
        pairs = load_table("class12_confused_pairs_efficientnet_b0_test.csv")[["true", "predicted", "count", "share_of_true_class"]].copy()
        pairs["share_of_true_class"] = pairs["share_of_true_class"].map(lambda v: f"{v * 100:.1f}%")
        st.dataframe(
            pairs.rename(columns={"true": "True Class", "predicted": "Predicted As", "count": "Count", "share_of_true_class": "Share"}),
            hide_index=True, width="stretch",
        )

    with st.expander("Leakage-Aware Data Split Details"):
        st.image(str(FIGURES_DIR / "block_data_split.png"), width=680)
        leak = load_table("leakage_check.csv")[[
            "split", "groups_crossing_parts", "pairs_train_val", "pairs_train_test", "val_images_with_train_twin", "test_images_with_train_twin"
        ]].copy()
        leak["split"] = leak["split"].map(lambda s: SPLIT_DISPLAY.get(s, s))
        for col in ["pairs_train_test", "test_images_with_train_twin"]:
            leak[col] = leak[col].map(lambda v: "—" if pd.isna(v) else str(int(v)))
        st.dataframe(leak.rename(columns={
            "split": "Split Scheme",
            "groups_crossing_parts": "Crossing Groups",
            "pairs_train_val": "Train-Val Pairs",
            "pairs_train_test": "Train-Test Pairs",
            "val_images_with_train_twin": "Val Twins",
            "test_images_with_train_twin": "Test Twins",
        }), hide_index=True, width="stretch")


st.set_page_config(page_title="Solar Panel Fault Detection", layout="wide")
with st.sidebar:
    model_label = st.selectbox("Model", [m[0] for m in TOP3_MODELS], index=0)
    input_mode = st.radio("Input Mode", ["Upload Images", "Test Set Sample"], horizontal=True)

    uploaded_files, selected_cls, selected_file = None, None, None
    if input_mode == "Test Set Sample":
        test_df = load_test_split()
        selected_cls = st.selectbox("Fault Class", CLASS_NAMES)
        cls_files = list(test_df.loc[test_df["label"] == selected_cls, "file"])
        files = sorted(cls_files, key=lambda f: (int(Path(f).stem) if Path(f).stem.isdigit() else 0, Path(f).name))[:10]
        selected_file = st.selectbox(f"Test Image ({len(files)} samples)", files, format_func=lambda f: Path(f).name)
    else:
        uploaded_files = st.file_uploader(
            "Upload IR images",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            accept_multiple_files=True,
        )

    compare_top3 = st.checkbox("Compare Top 3 Models", value=False)
    st.divider()
    st.caption("Saksham Yadav (23102141) | B.Tech ECE, JIIT Noida")

st.title("Solar Panel Thermal Fault Detection")

tabs = st.tabs(["Fault Detection", "Model Comparison", "Dataset & System"])
with tabs[0]:
    fault_detection_tab(model_label, input_mode, uploaded_files, selected_cls, selected_file, compare_top3)
with tabs[1]:
    model_comparison_tab()
with tabs[2]:
    dataset_system_tab()
