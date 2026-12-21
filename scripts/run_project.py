"""Reviewer entry point: saved results, synthetic demo, verified real training, or local prediction."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FOLDERS = {"tweet": "kaggle_tweet", "sentiment140": "sentiment140"}
DESCRIPTIONS = {"tweet": "Analytics Vidhya racist/sexist detection",
                "sentiment140": "Sentiment140 negative/positive polarity"}


def display_metrics(path: Path, description: str) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    print(f"{description}: {data['selected_model']}; "
          f"accuracy={data['accuracy']:.2%}; macro-F1={data['f1_macro']:.2%}")


def show_results(dataset: str) -> None:
    print("SAVED REAL-DATA RESULTS (21 December 2026; no new training)")
    for name, folder in FOLDERS.items():
        if dataset in (name, "all"):
            display_metrics(ROOT / "results" / folder / "final_test_metrics.json", DESCRIPTIONS[name])
    print("Source: results/README.md")


def demo(output: Path) -> None:
    import pandas as pd
    from src.sentiment_analysis import train_and_evaluate, predict_texts

    print("SYNTHETIC DEMO ONLY — not a real sentiment benchmark.", flush=True)
    data = pd.DataFrame({"text": [f"bad awful disappointing experience example {i}" for i in range(30)]
                                + [f"good wonderful happy experience example {i}" for i in range(30)],
                         "label": [0] * 30 + [1] * 30})
    train_and_evaluate(data, output)
    display_metrics(output / "final_test_metrics.json", "Synthetic holdout")
    print(predict_texts(output / "best_sentiment_pipeline.joblib",
                        ["I had a wonderful experience", "This was disappointing"],
                        {0: "Negative", 1: "Positive"}).to_string(index=False))


def full(name: str, output: Path) -> None:
    from scripts.download_datasets import SOURCES, digest
    from src.sentiment_analysis import load_tweet_csv, load_sentiment140, train_and_evaluate

    filename, expected = next(iter(SOURCES[name][2].values()))
    data = ROOT / "data" / filename
    print(f"Checking source fingerprint for {filename}...", flush=True)
    if not data.is_file():
        raise FileNotFoundError(f"Missing {filename}. Review the source terms and run "
                                f"python scripts/download_datasets.py --dataset {name}")
    if digest(data) != expected:
        raise ValueError(f"Source fingerprint mismatch for {filename}; check the original download.")
    print(f"Training {DESCRIPTIONS[name]}...", flush=True)
    frame = load_tweet_csv(data) if name == "tweet" else load_sentiment140(data)
    comparison, _ = train_and_evaluate(frame, output)
    print(comparison.to_string(index=False))
    display_metrics(output / "final_test_metrics.json", DESCRIPTIONS[name])


def record_runtime(output: Path, mode: str, started: float) -> None:
    elapsed = perf_counter() - started
    (output / "runtime.json").write_text(json.dumps({
        "mode": mode, "elapsed_seconds": round(elapsed, 3),
        "python": platform.python_version(), "platform": platform.platform(),
        "visible_logical_cpus": os.cpu_count(),
        "scope": "Execution only; excludes installation and dataset download.",
    }, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("results", "demo", "full", "predict"), default="results")
    parser.add_argument("--dataset", choices=("tweet", "sentiment140", "all"), default="all")
    parser.add_argument("--text", help="Text for predict mode (requires a locally trained model).")
    args = parser.parse_args()
    if args.mode == "predict" and (args.dataset == "all" or not args.text or not args.text.strip()):
        parser.error("predict requires --dataset tweet or sentiment140 and non-empty --text")
    started = perf_counter()
    try:
        if args.mode == "results":
            show_results(args.dataset)
        elif args.mode == "demo":
            output = ROOT / "models/reviewer_demo"
            demo(output)
            record_runtime(output, "synthetic_demo", started)
        elif args.mode == "predict":
            from src.sentiment_analysis import predict_texts
            path = ROOT / "models" / FOLDERS[args.dataset] / "best_sentiment_pipeline.joblib"
            if not path.is_file():
                raise FileNotFoundError(f"Train locally first: python scripts/run_project.py full --dataset {args.dataset}")
            names = {0: "Negative", 1: "Positive"} if args.dataset == "sentiment140" else {0: "Other/non-target", 1: "Racist/sexist"}
            print("Educational model prediction; not a verified label.")
            try:
                print(predict_texts(path, [args.text], names).to_string(index=False))
            except AttributeError as exc:
                raise ValueError("The saved model could not resolve its original Python preprocessor. "
                                 f"Retrain locally using full --dataset {args.dataset}.") from exc
        else:
            for name, folder in FOLDERS.items():
                if args.dataset in (name, "all"):
                    phase_start = perf_counter()
                    output = ROOT / "models" / folder
                    full(name, output)
                    record_runtime(output, name, phase_start)
                    print(f"{name} completed in {perf_counter() - phase_start:.2f}s", flush=True)
    except (OSError, ValueError, ImportError) as exc:
        print(f"Run failed after {perf_counter() - started:.2f}s: {exc}", file=sys.stderr)
        print("See RUN_GUIDE.md for installation and troubleshooting.", file=sys.stderr)
        return 1
    print(f"Completed {args.mode} in {perf_counter() - started:.2f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
