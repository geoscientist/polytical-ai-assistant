"""
v3: Fake / AI-generated content detector for political text and images.

Implements three detection methods:
  A. GPT-2 perplexity  — lower perplexity → more AI-like
  B. RoBERTa classifier — fine-tuned ChatGPT detector (Hello-SimpleAI)
  C. Both              — average of A and B

Optional: image deepfake detection via ViT (Wvolf/ViT-Deepfake-Detection).

All models run locally (CPU / MPS). No external API required.

Usage (CLI):
    python fake_detector.py --text "Кандидат обещал снизить налоги на 50%."
    python fake_detector.py --text "..." --method both
    python fake_detector.py --image data/images/sample.jpg
    python fake_detector.py --batch data/test_texts.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

# ── Model caches ──────────────────────────────────────────────────────────────

_gpt2_cache: dict = {}
_roberta_cache: dict = {}
_deepfake_cache: dict = {}

# ── TODO (Task 3 · Step 1) ────────────────────────────────────────────────────
# Calibrate the perplexity threshold for your dataset.
#
# How to find the right value:
#   1. Run the detector on 5–10 real human texts from your dataset:
#        python fake_detector.py --text "..." --method perplexity
#   2. Note the perplexity values for human texts (expect ~80–250+).
#   3. Do the same for 5–10 AI-generated texts (expect ~15–50).
#   4. Set the threshold to a value between the two clusters.
#
# Current default: 45.0 (works reasonably for English; Russian may differ).
# Adjust this number based on your experiments:
_PPL_AI_THRESHOLD = 45.0  # ← change this value after calibration
# ─────────────────────────────────────────────────────────────────────────────


def _get_device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# ── Method A: GPT-2 perplexity ────────────────────────────────────────────────

def load_gpt2():
    """Load GPT-2 model and tokenizer, cached after first call."""
    if _gpt2_cache:
        return _gpt2_cache["model"], _gpt2_cache["tokenizer"]

    import torch
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    device = _get_device()
    print("Loading GPT-2 (perplexity scorer)...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    model.eval()
    _gpt2_cache["model"] = model
    _gpt2_cache["tokenizer"] = tokenizer
    _gpt2_cache["device"] = device
    return model, tokenizer


def get_perplexity(text: str) -> float:
    """Compute GPT-2 perplexity for the given text.

    Lower perplexity → text is more predictable → more likely AI-generated.
    Typical ranges: human ~50-250+, AI ~10-45.
    """
    import torch

    model, tokenizer = load_gpt2()
    device = _gpt2_cache["device"]

    # GPT-2 max context is 1024 tokens — truncate if needed
    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=1024,
        truncation=True,
    )
    input_ids = inputs["input_ids"].to(device)

    with torch.no_grad():
        loss = model(input_ids, labels=input_ids).loss

    return math.exp(loss.item())


def _perplexity_to_ai_score(ppl: float) -> float:
    """Map perplexity to a 0-1 AI-probability score.

    ppl=10  → ~0.83 (very likely AI)
    ppl=45  → ~0.50 (boundary)
    ppl=200 → ~0.20 (likely human)
    """
    return 1.0 / (1.0 + ppl / _PPL_AI_THRESHOLD)


# ── Method B: RoBERTa ChatGPT detector ───────────────────────────────────────

def load_roberta_detector():
    """Load the RoBERTa AI-text classifier, cached after first call.

    Model: Hello-SimpleAI/chatgpt-detector-roberta
    Trained to distinguish human text from ChatGPT-generated text.
    Labels: LABEL_0 = human, LABEL_1 = AI-generated.
    """
    if _roberta_cache:
        return _roberta_cache["pipeline"]

    from transformers import pipeline

    device = _get_device()
    # map MPS → device index for pipeline; for CPU/CUDA use -1/0
    device_arg = 0 if device == "cuda" else -1  # MPS handled by auto

    print("Loading RoBERTa AI-text detector (Hello-SimpleAI/chatgpt-detector-roberta)...")
    print("(First run: ~498 MB download)")
    detector = pipeline(
        "text-classification",
        model="Hello-SimpleAI/chatgpt-detector-roberta",
        device=device_arg,
        truncation=True,
        max_length=512,
    )
    _roberta_cache["pipeline"] = detector
    return detector


def classify_roberta(text: str) -> dict[str, float]:
    """Run the RoBERTa detector. Returns {label: score} dict.

    LABEL_1 = AI-generated probability.
    """
    detector = load_roberta_detector()
    results = detector(text, truncation=True, max_length=512)
    # pipeline returns list of {label, score}
    return {r["label"]: r["score"] for r in results}


def _roberta_to_ai_score(scores: dict[str, float]) -> float:
    """Extract AI-probability from RoBERTa output."""
    return scores.get("LABEL_1", scores.get("ChatGPT", 0.0))


# ── Linguistic pattern analysis ───────────────────────────────────────────────

def _count_repeated_ngrams(text: str, n: int = 3, min_count: int = 3) -> int:
    """Count how many distinct n-grams appear at least min_count times."""
    words = text.lower().split()
    if len(words) < n:
        return 0
    ngrams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    counts = Counter(ngrams)
    return sum(1 for c in counts.values() if c >= min_count)


def _sentence_length_std(text: str) -> float:
    """Return standard deviation of sentence lengths in characters."""
    sentences = re.split(r"[.!?]+", text)
    lengths = [len(s.strip()) for s in sentences if len(s.strip()) > 5]
    if len(lengths) < 2:
        return 0.0
    mean = sum(lengths) / len(lengths)
    variance = sum((l - mean) ** 2 for l in lengths) / len(lengths)
    return math.sqrt(variance)


def analyze_patterns(text: str, perplexity: float | None = None) -> list[str]:
    """Return a list of suspicious AI-like pattern descriptions."""
    flags: list[str] = []

    if perplexity is not None and perplexity < _PPL_AI_THRESHOLD:
        flags.append(f"Unusually low perplexity ({perplexity:.1f}) — text is highly predictable")

    repeated = _count_repeated_ngrams(text, n=3, min_count=3)
    if repeated > 0:
        flags.append(f"Repeated trigram structures ({repeated} trigrams appear 3+ times)")

    std = _sentence_length_std(text)
    if 0 < std < 15:
        flags.append(f"High sentence length uniformity (σ={std:.1f} chars) — typical of AI")

    words = text.split()
    if len(words) > 20:
        # Check for absence of colloquialisms — rough proxy: no contractions / fillers
        colloquial_markers = re.findall(r"\b(ну|вот|типа|короче|блин|эх|ладно|ок)\b", text.lower())
        if not colloquial_markers:
            flags.append("No colloquialisms or informal markers detected")

    # Very long text with perfect paragraph structure
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paragraphs) >= 3:
        para_lengths = [len(p) for p in paragraphs]
        para_mean = sum(para_lengths) / len(para_lengths)
        para_std = math.sqrt(sum((l - para_mean) ** 2 for l in para_lengths) / len(para_lengths))
        if para_std / (para_mean + 1) < 0.2:
            flags.append("Paragraph lengths are suspiciously uniform")

    # ── TODO (Task 3 · Step 2) ────────────────────────────────────────────
    # Add 1–2 new pattern rules that detect AI-generated political text.
    # Each rule should append a descriptive string to `flags`.
    #
    # Ideas for Russian political text:
    #
    # Rule A — Bureaucratic vocabulary
    #   AI often overuses formal bureaucratic phrases. Count them:
    #
    #   bureaucratic = re.findall(
    #       r"\b(обеспечение|реализация|в рамках|в соответствии|эффективный|комплексный)\b",
    #       text.lower()
    #   )
    #   if len(bureaucratic) > 3:
    #       flags.append(f"Heavy bureaucratic vocabulary ({len(bureaucratic)} markers)")
    #
    # Rule B — Absence of first-person pronouns
    #   Human political speech uses "я", "мы", "нас". AI text often avoids them:
    #
    #   first_person = re.findall(r"\b(я|мы|нас|нам|меня|мне)\b", text.lower())
    #   if len(text.split()) > 30 and not first_person:
    #       flags.append("No first-person pronouns — unusual for a speech or statement")
    #
    # Implement at least one rule and test it on 3 real + 3 AI texts.
    # Does it reduce false positives, or create new ones? Discuss in your report.
    # ─────────────────────────────────────────────────────────────────────

    return flags


# ── Combined analysis ─────────────────────────────────────────────────────────

def analyze_text(text: str, method: str = "roberta") -> dict:
    """Analyse text for AI-generation probability.

    Args:
        text:   input text (any length; long texts are truncated internally)
        method: "perplexity" | "roberta" | "both"

    Returns:
        {
            "is_ai_generated": bool,
            "confidence": float,        # 0-1
            "method": str,
            "perplexity": float | None,
            "roberta_score": float | None,
            "patterns": list[str],
            "explanation": str,
        }
    """
    if not text or not text.strip():
        return {
            "is_ai_generated": False,
            "confidence": 0.0,
            "method": method,
            "perplexity": None,
            "roberta_score": None,
            "patterns": [],
            "explanation": "No text provided.",
        }

    ppl: float | None = None
    roberta_score: float | None = None

    if method in ("perplexity", "both"):
        ppl = get_perplexity(text)

    if method in ("roberta", "both"):
        scores = classify_roberta(text)
        roberta_score = _roberta_to_ai_score(scores)

    # Compute final confidence
    if method == "perplexity":
        confidence = _perplexity_to_ai_score(ppl)
    elif method == "roberta":
        confidence = roberta_score
    else:  # both
        confidence = (_perplexity_to_ai_score(ppl) + roberta_score) / 2.0

    is_ai = confidence >= 0.5
    patterns = analyze_patterns(text, ppl)

    # Build explanation
    pct = int(confidence * 100)
    verdict = "likely AI-generated" if is_ai else "likely human-written"
    explanation = f"This text is {pct}% {verdict}."
    if patterns:
        explanation += f" Suspicious patterns detected: {len(patterns)}."
    if ppl is not None:
        explanation += f" GPT-2 perplexity: {ppl:.1f}."
    if roberta_score is not None:
        explanation += f" RoBERTa AI score: {int(roberta_score * 100)}%."

    return {
        "is_ai_generated": is_ai,
        "confidence": round(confidence, 4),
        "method": method,
        "perplexity": round(ppl, 2) if ppl is not None else None,
        "roberta_score": round(roberta_score, 4) if roberta_score is not None else None,
        "patterns": patterns,
        "explanation": explanation,
    }


# ── Image deepfake detection (optional) ──────────────────────────────────────

def load_deepfake_detector():
    """Load ViT deepfake image detector, cached after first call.

    Model: Wvolf/ViT-Deepfake-Detection
    Returns None if model is unavailable.
    """
    if "loaded" in _deepfake_cache:
        return _deepfake_cache.get("pipeline")

    try:
        from transformers import pipeline

        print("Loading ViT deepfake detector (Wvolf/ViT-Deepfake-Detection)...")
        print("(First run: ~330 MB download)")
        detector = pipeline(
            "image-classification",
            model="Wvolf/ViT-Deepfake-Detection",
        )
        _deepfake_cache["pipeline"] = detector
        _deepfake_cache["loaded"] = True
        return detector
    except Exception as e:
        print(f"Warning: deepfake detector not available: {e}")
        _deepfake_cache["pipeline"] = None
        _deepfake_cache["loaded"] = True
        return None


def detect_deepfake(image_path: str) -> dict | None:
    """Classify an image as REAL or FAKE (deepfake).

    Returns None if the model could not be loaded.
    Returns:
        {
            "is_fake": bool,
            "confidence": float,
            "label": "FAKE" | "REAL",
            "raw_scores": dict[str, float],
        }
    """
    detector = load_deepfake_detector()
    if detector is None:
        return None

    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    results = detector(image)
    scores = {r["label"]: r["score"] for r in results}

    # The model may use labels like "Fake"/"Real" (case-insensitive)
    fake_score = 0.0
    for label, score in scores.items():
        if "fake" in label.lower():
            fake_score = max(fake_score, score)

    is_fake = fake_score >= 0.5
    label = "FAKE" if is_fake else "REAL"

    return {
        "is_fake": is_fake,
        "confidence": round(fake_score if is_fake else 1 - fake_score, 4),
        "label": label,
        "raw_scores": {k: round(v, 4) for k, v in scores.items()},
    }


# ── Batch evaluation ──────────────────────────────────────────────────────────

def evaluate_batch(
    test_file: str,
    method: str = "roberta",
) -> dict:
    """Evaluate detector accuracy on a labeled JSON dataset.

    Expected format:
        [{"text": "...", "label": "human"|"ai", ...}, ...]

    Returns accuracy, precision, recall, F1 for the AI class.
    """
    with open(test_file, encoding="utf-8") as f:
        data = json.load(f)

    tp = fp = tn = fn = 0
    results = []
    for item in data:
        text = item.get("text", "")
        true_label = item.get("label", "").lower()
        if true_label not in ("human", "ai"):
            continue
        result = analyze_text(text, method)
        pred_ai = result["is_ai_generated"]
        true_ai = true_label == "ai"
        if pred_ai and true_ai:
            tp += 1
        elif pred_ai and not true_ai:
            fp += 1
        elif not pred_ai and true_ai:
            fn += 1
        else:
            tn += 1
        results.append({**item, "predicted": "ai" if pred_ai else "human", "confidence": result["confidence"]})

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "total": total,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "results": results,
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="AI-generated content detector")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Analyze a text string for AI generation")
    group.add_argument("--image", help="Detect if an image is a deepfake")
    group.add_argument("--batch", metavar="JSON_FILE", help="Batch evaluation against labeled dataset")

    parser.add_argument(
        "--method",
        choices=["perplexity", "roberta", "both"],
        default="roberta",
        help="Text detection method (default: roberta)",
    )
    parser.add_argument("--output", help="Save results to JSON file")
    args = parser.parse_args()

    if args.text:
        print(f"\nAnalyzing text (method={args.method})...")
        print(f"Text: {args.text[:120]}{'...' if len(args.text) > 120 else ''}\n")
        result = analyze_text(args.text, args.method)

        verdict = "AI-GENERATED" if result["is_ai_generated"] else "HUMAN"
        pct = int(result["confidence"] * 100)
        print(f"Verdict:    {verdict}")
        print(f"Confidence: {pct}%")
        if result["perplexity"] is not None:
            print(f"Perplexity: {result['perplexity']:.1f}")
        if result["roberta_score"] is not None:
            print(f"RoBERTa:    {int(result['roberta_score'] * 100)}%")
        print(f"\nExplanation: {result['explanation']}")
        if result["patterns"]:
            print("\nSuspicious patterns:")
            for p in result["patterns"]:
                print(f"  ⚠ {p}")
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"\nSaved to {args.output}")

    elif args.image:
        print(f"\nAnalyzing image: {args.image}")
        result = detect_deepfake(args.image)
        if result is None:
            print("Deepfake detector model unavailable.")
        else:
            verdict = "FAKE (deepfake)" if result["is_fake"] else "REAL"
            print(f"Verdict:    {verdict}")
            print(f"Confidence: {int(result['confidence'] * 100)}%")
            print(f"Raw scores: {result['raw_scores']}")
        if args.output and result:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

    elif args.batch:
        print(f"\nBatch evaluation: {args.batch} (method={args.method})")
        metrics = evaluate_batch(args.batch, args.method)
        print(f"\nResults ({metrics['total']} samples):")
        print(f"  Accuracy:  {metrics['accuracy']:.1%}")
        print(f"  Precision: {metrics['precision']:.1%}")
        print(f"  Recall:    {metrics['recall']:.1%}")
        print(f"  F1:        {metrics['f1']:.1%}")
        print(f"  TP={metrics['tp']} FP={metrics['fp']} TN={metrics['tn']} FN={metrics['fn']}")
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)
            print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
