"""
Task 1: Zero-shot image classification with CLIP.

Usage:
    python clip_classifier.py --images data/images/ --template canonical
    python clip_classifier.py --images data/images/ --template political --eval data/labels.json
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

CATEGORIES = [
    "rally",
    "candidate portrait",
    "policy infographic",
    "attack ad",
    "constituent meeting",
    # ── TODO (Task 1 · Step 1) ────────────────────────────────────────────
    # Add 2–3 new image categories relevant to Russian political science.
    # Each category becomes a text prompt for CLIP to compare against.
    #
    # Ideas: "party congress", "press conference", "electoral debate",
    #        "protest march", "victory celebration"
    #
    # You can also try Russian-language categories — does CLIP understand them?
    #   "партийный съезд", "пресс-конференция", "предвыборные дебаты"
    #
    # After adding categories, re-run the classifier and check whether
    # accuracy on your test set improves or degrades.
    # ─────────────────────────────────────────────────────────────────────
]

PROMPT_TEMPLATES = {
    "canonical": "a photo of a {}",
    "political": "political {} in Russia",
    "news": "news photograph of a {}",
    # ── TODO (Task 1 · Step 2) ────────────────────────────────────────────
    # Write your own prompt template and add it here.
    # A good template adds political/geographic context that helps CLIP.
    #
    # Try one of these (replace "..." with a descriptive phrase):
    #   "russian_2021": "a 2021 Russian election photograph of a {}",
    #   "social_media": "social media photo of a {}",
    #   "your_key":     "...",
    #
    # Then run: python clip_classifier.py --images data/images/ --template your_key
    # Compare the confusion matrices for each template. Which works best, and why?
    # ─────────────────────────────────────────────────────────────────────
}

_clip_cache: dict = {}


def load_clip():
    """Load CLIP model and processor, cached after first call."""
    if _clip_cache:
        return _clip_cache["model"], _clip_cache["processor"]

    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Loading CLIP on {device}...")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    _clip_cache["model"] = model
    _clip_cache["processor"] = processor
    _clip_cache["device"] = device
    return model, processor


def classify_image(
    image_path: str,
    categories: list[str] = CATEGORIES,
    template: str = "a photo of a {}",
) -> dict[str, float]:
    """Return softmax similarity scores for each category."""
    import torch

    model, processor = load_clip()
    device = _clip_cache["device"]

    image = Image.open(image_path).convert("RGB")
    texts = [template.format(c) for c in categories]

    inputs = processor(text=texts, images=image, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits_per_image[0]
        probs = logits.softmax(dim=-1).cpu().numpy()

    return {cat: float(p) for cat, p in zip(categories, probs)}


def classify_batch(
    image_dir: str,
    categories: list[str] = CATEGORIES,
    template: str = "a photo of a {}",
) -> list[dict]:
    """Classify all images in a directory. Returns list of result dicts."""
    results = []
    image_dir = Path(image_dir)
    image_paths = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not image_paths:
        print(f"No images found in {image_dir}")
        return results

    for path in image_paths:
        scores = classify_image(str(path), categories, template)
        predicted = max(scores, key=scores.get)
        results.append({"file": path.name, "predicted": predicted, "scores": scores})
        print(f"  {path.name:40s} → {predicted}")

    return results


def evaluate(
    predictions: list[dict], ground_truth: dict[str, str]
) -> tuple[float, np.ndarray, list[str]]:
    """Compute accuracy and confusion matrix against ground truth labels.

    Args:
        predictions: output of classify_batch
        ground_truth: dict mapping filename → true category label
    Returns:
        (accuracy, confusion_matrix, label_list)
    """
    from sklearn.metrics import confusion_matrix

    labels = sorted(set(ground_truth.values()))
    label_idx = {l: i for i, l in enumerate(labels)}

    y_true, y_pred = [], []
    for r in predictions:
        fname = r["file"]
        if fname not in ground_truth:
            continue
        y_true.append(label_idx[ground_truth[fname]])
        pred = r["predicted"]
        y_pred.append(label_idx.get(pred, -1))

    if not y_true:
        return 0.0, np.zeros((len(labels), len(labels)), dtype=int), labels

    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    return accuracy, cm, labels


def plot_confusion_matrix(cm: np.ndarray, labels: list[str]):
    """Return a matplotlib Figure with the confusion matrix heatmap."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted",
        ylabel="True",
        title="CLIP Zero-Shot Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description="CLIP zero-shot image classifier")
    parser.add_argument("--images", required=True, help="Directory with images")
    parser.add_argument(
        "--template",
        choices=list(PROMPT_TEMPLATES.keys()),
        default="canonical",
        help="Prompt template style",
    )
    parser.add_argument(
        "--eval",
        metavar="LABELS_JSON",
        help="Path to labels.json for accuracy evaluation",
    )
    parser.add_argument(
        "--output", help="Save results JSON to this path", default=None
    )
    args = parser.parse_args()

    template = PROMPT_TEMPLATES[args.template]
    print(f"\nTemplate: '{template}'")
    print(f"Categories: {CATEGORIES}\n")

    results = classify_batch(args.images, CATEGORIES, template)

    if args.eval:
        with open(args.eval) as f:
            ground_truth = json.load(f)
        accuracy, cm, labels = evaluate(results, ground_truth)
        print(f"\nAccuracy: {accuracy:.1%} on {len(ground_truth)} labeled images")
        fig = plot_confusion_matrix(cm, labels)
        out_path = "confusion_matrix.png"
        fig.savefig(out_path, dpi=150)
        print(f"Confusion matrix saved to {out_path}")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Results saved to {args.output}")

    # Compare templates if no eval provided
    if not args.eval and len(results) > 0:
        print(f"\nClassified {len(results)} images.")
        from collections import Counter
        dist = Counter(r["predicted"] for r in results)
        print("Prediction distribution:")
        for cat, count in dist.most_common():
            print(f"  {cat:30s}: {count}")


if __name__ == "__main__":
    main()
