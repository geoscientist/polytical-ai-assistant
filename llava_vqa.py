"""
Task 2: Visual Question Answering with LLaVA via Ollama.

Requires Ollama running locally with the llava model:
    brew install ollama
    ollama pull llava
    ollama serve   # runs on http://localhost:11434

Usage:
    python llava_vqa.py --image data/images/sample.jpg
    python llava_vqa.py --image data/images/sample.jpg --question expression
    python llava_vqa.py --images data/images/ --question signs --eval data/labels_vqa.json
"""

import argparse
import base64
import json
from pathlib import Path

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llava"

QUESTIONS = {
    "signs": (
        "What text is written on the signs or banners in this image? "
        "List each inscription exactly as shown. If there are no signs, say 'none'."
    ),
    "expression": (
        "What is the emotional expression of the main person in this image? "
        "Answer with exactly one word: happy, serious, angry, or neutral."
    ),
    "background": (
        "What objects are visible in the background of this image? "
        "List only those present from: flags, logos, crowds, empty room, podium, microphones."
    ),
    "eye_contact": (
        "Is the main person making direct eye contact with the camera? "
        "Answer with exactly one word: yes or no."
    ),
    # ── TODO (Task 2 · Step 1) ────────────────────────────────────────────
    # Add 2 new questions that are useful for Russian political image analysis.
    # Keep answers short and structured so they are easy to evaluate.
    #
    # Template:  "your_key": "Your question here. Answer format: ...",
    #
    # Ideas:
    #   "party_symbols": "What political party symbols, logos, or flags are
    #                     visible? List each one. If none, say 'none'.",
    #
    #   "crowd_size":    "How many people are visible in this image?
    #                     Choose one: single person, small group (2–10),
    #                     large crowd (more than 10).",
    #
    #   "setting":       "Where does this scene take place? Choose one:
    #                     outdoors, indoor hall, studio, other.",
    #
    # After adding your questions, run:
    #   python llava_vqa.py --images data/images/ --question your_key
    # Compare LLaVA's answers to your own manual labels. Where does it fail?
    # ─────────────────────────────────────────────────────────────────────
}


def _encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def check_ollama(model: str = DEFAULT_MODEL) -> bool:
    """Return True if Ollama is running and the model is available."""
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=3)
        if resp.status_code != 200:
            return False
        names = [m["name"] for m in resp.json().get("models", [])]
        return any(model in n for n in names)
    except requests.exceptions.ConnectionError:
        return False


def ask_image(
    image_path: str,
    question: str,
    model: str = DEFAULT_MODEL,
    ollama_url: str = OLLAMA_URL,
) -> str:
    """Send an image + question to LLaVA via Ollama and return the answer."""
    payload = {
        "model": model,
        "prompt": question,
        "images": [_encode_image(image_path)],
        "stream": False,
    }
    try:
        resp = requests.post(ollama_url, json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Cannot connect to Ollama. Run: ollama serve"
        )
    except requests.exceptions.HTTPError as e:
        raise RuntimeError(f"Ollama error: {e}")


def ask_batch(
    image_paths: list[str],
    question_keys: list[str] | None = None,
    model: str = DEFAULT_MODEL,
) -> list[dict]:
    """Run all selected questions for each image.

    Args:
        image_paths: list of image file paths
        question_keys: keys from QUESTIONS to ask (default: all)
    Returns:
        list of dicts with keys: file, answers (dict key→answer)
    """
    if question_keys is None:
        question_keys = list(QUESTIONS.keys())

    results = []
    for path in image_paths:
        print(f"  Processing {Path(path).name}...")
        answers = {}
        for key in question_keys:
            question = QUESTIONS[key]
            answer = ask_image(path, question, model)
            answers[key] = answer
            print(f"    [{key}] {answer[:80]}")
        results.append({"file": Path(path).name, "answers": answers})

    return results


def evaluate_answers(
    predictions: list[dict],
    ground_truth: dict[str, dict[str, str]],
) -> dict[str, float]:
    """Compute per-question accuracy against human-coded ground truth.

    Args:
        predictions: output of ask_batch
        ground_truth: dict mapping filename → {question_key: expected_answer}
    Returns:
        dict mapping question_key → accuracy (0–1)
    """
    correct: dict[str, int] = {}
    total: dict[str, int] = {}

    for r in predictions:
        fname = r["file"]
        if fname not in ground_truth:
            continue
        expected = ground_truth[fname]
        for key, pred in r["answers"].items():
            if key not in expected:
                continue
            total[key] = total.get(key, 0) + 1
            # Case-insensitive match on first word (for single-word answers)
            pred_clean = pred.strip().lower().split()[0] if pred.strip() else ""
            exp_clean = expected[key].strip().lower().split()[0]
            if pred_clean == exp_clean:
                correct[key] = correct.get(key, 0) + 1

    return {
        key: correct.get(key, 0) / total[key]
        for key in total
    }


def main():
    parser = argparse.ArgumentParser(description="LLaVA VQA via Ollama")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="Single image path")
    group.add_argument("--images", help="Directory of images for batch processing")
    parser.add_argument(
        "--question",
        choices=list(QUESTIONS.keys()),
        help="Ask a specific question (default: all questions)",
    )
    parser.add_argument(
        "--prompt",
        help="Custom free-text question (overrides --question)",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help="Ollama model name (default: llava)"
    )
    parser.add_argument(
        "--eval",
        metavar="LABELS_JSON",
        help="Ground truth JSON: {filename: {question_key: answer}}",
    )
    parser.add_argument("--output", help="Save results JSON to this path")
    args = parser.parse_args()

    if not check_ollama(args.model):
        print(
            f"ERROR: Ollama not running or model '{args.model}' not found.\n"
            "  1. Install: brew install ollama\n"
            f"  2. Pull model: ollama pull {args.model}\n"
            "  3. Start server: ollama serve"
        )
        return

    if args.image:
        # Single image mode
        if args.prompt:
            answer = ask_image(args.image, args.prompt, args.model)
            print(f"\nQ: {args.prompt}\nA: {answer}")
        else:
            keys = [args.question] if args.question else list(QUESTIONS.keys())
            print(f"\nImage: {args.image}")
            for key in keys:
                answer = ask_image(args.image, QUESTIONS[key], args.model)
                print(f"\n[{key}]\nQ: {QUESTIONS[key]}\nA: {answer}")
    else:
        # Batch mode
        image_dir = Path(args.images)
        image_paths = sorted(
            str(p)
            for p in image_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        if not image_paths:
            print(f"No images found in {image_dir}")
            return

        keys = [args.question] if args.question else None
        print(f"\nProcessing {len(image_paths)} images...")
        results = ask_batch(image_paths, keys, args.model)

        if args.eval:
            with open(args.eval) as f:
                ground_truth = json.load(f)
            accuracies = evaluate_answers(results, ground_truth)
            print("\nPer-question accuracy:")
            for key, acc in accuracies.items():
                print(f"  {key:20s}: {acc:.1%}")

        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
