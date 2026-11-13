# Standalone CLI demo: classify single IR images and save input + Grad-CAM overlay.
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from eval_and_export import default_layer, gradcam, overlay
from train import FIGURES_DIR, TABLES_DIR, image_tensor, load_metadata, load_trained, read_image


def predict_images(run_name, images, out_dir=None, save_csv=True):
    model, config = load_trained(run_name)
    class_names = config["class_names"]
    layer = default_layer(model, config)
    meta = load_metadata()
    true_label = dict(zip(meta["file"].str.split("/").str[-1], meta["label"]))
    fig_dir = Path(out_dir) if out_dir else FIGURES_DIR
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for image in images:
        tensor = image_tensor(image, config["size"], config["preprocess"])
        heat, probs, pred = gradcam(model, layer, tensor)
        top = probs.argsort()[::-1][:3]
        name = Path(image).name
        print(f"{name} (true class: {true_label.get(name, 'unknown')}):")
        row = {"image": name, "true_label": true_label.get(name, "")}
        for rank, k in enumerate(top, 1):
            print(f"  {rank}. {class_names[k]:<15} {probs[k]:.3f}")
            row[f"top{rank}"] = class_names[k]
            row[f"prob{rank}"] = round(float(probs[k]), 3)
        rows.append(row)

        gray = read_image(image, config["size"], "none")
        fig, axes = plt.subplots(1, 2, figsize=(4.2, 3.6))
        axes[0].imshow(gray, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("Input", fontsize=9)
        axes[1].imshow(overlay(gray, heat))
        axes[1].set_title(f"Grad-CAM: {class_names[pred]}", fontsize=9)
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
        footer = "   ".join(f"{class_names[k]} {probs[k]:.2f}" for k in top)
        fig.text(0.5, 0.02, footer, ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        out_path = fig_dir / f"demo_{Path(image).stem}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"  saved: {out_path}")

    if save_csv:
        pd.DataFrame(rows).to_csv(TABLES_DIR / "demo_predictions.csv", index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run name inside runs/")
    p.add_argument("--images", nargs="+", required=True, help="one or more grayscale IR images")
    p.add_argument("--out_dir", help="optional directory for output figures")
    p.add_argument("--no_csv", action="store_true", help="skip overwriting demo_predictions.csv")
    args = p.parse_args()
    predict_images(args.run, args.images, args.out_dir, save_csv=not args.no_csv)


if __name__ == "__main__":
    main()
