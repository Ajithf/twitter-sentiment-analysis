"""Check the integrity of committed aggregate evidence without downloading tweets."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("folder", ["kaggle_tweet", "sentiment140"])
def test_real_data_evidence_consistency(folder):
    directory = ROOT / "results" / folder
    audit = json.loads((directory / "source_audit.json").read_text())
    split = json.loads((directory / "data_audit.json").read_text())
    result = json.loads((directory / "final_test_metrics.json").read_text())
    comparison = pd.read_csv(directory / "model_comparison.csv")
    assert audit["raw_rows"] == split["original_rows"]
    assert audit["cleanup"]["clean_rows"] == split["clean_rows"]
    assert sum(split[key] for key in ["train_rows", "validation_rows", "test_rows"]) == split["clean_rows"]
    assert sum(sum(row) for row in result["confusion_matrix"]) == split["test_rows"]
    matrix = result["confusion_matrix"]
    assert result["accuracy"] == pytest.approx((matrix[0][0] + matrix[1][1]) / split["test_rows"])
    selected = comparison.loc[comparison["selected_for_final_test"]]
    assert len(selected) == 1
    assert selected.iloc[0]["model"] == result["selected_model"]
    assert selected.iloc[0]["validation_f1_weighted"] == comparison["validation_f1_weighted"].max()
    with (ROOT / "src" / "sentiment_analysis.py").open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == audit["pipeline_source_sha256"]
