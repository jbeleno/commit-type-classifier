"""Integration tests for the unified inference layer."""
from __future__ import annotations

import pytest
from typer.testing import CliRunner

from app import cli
from src import inference
from src.config import TARGET_CLASSES
from src.inference import AVAILABLE_MODELS, model_is_available, predict


@pytest.fixture(scope="module")
def trained_models() -> list[str]:
    return [m for m in AVAILABLE_MODELS if model_is_available(m)]


def test_ensemble_needs_every_member(monkeypatch, tmp_path):
    (tmp_path / "ensemble").mkdir()
    (tmp_path / "ensemble" / "weights.json").write_text('{"models": ["cnn_text"], "weights": [1]}')
    monkeypatch.setattr(inference, "MODELS_DIR", tmp_path)
    assert not model_is_available("ensemble")

    (tmp_path / "cnn_text").mkdir()
    (tmp_path / "cnn_text" / "model.weights.h5").touch()
    assert model_is_available("ensemble")


def test_cli_predict_prints_the_label(monkeypatch):
    fake = inference.Prediction("fix", 0.9, {"fix": 0.9, "feat": 0.1}, "baseline_tfidf")
    monkeypatch.setattr(cli, "predict", lambda message, diff, model: fake)
    result = CliRunner().invoke(cli.app, ["predict", "-m", "handle empty cart", "--no-log"])
    assert result.exit_code == 0
    assert "fix" in result.output


def test_predict_returns_known_label(trained_models):
    if not trained_models:
        pytest.skip("no trained model: run `make train-baseline` first")
    pred = predict("fix login bug", "diff --git a/auth.py b/auth.py\n+ fix", trained_models[0])
    assert pred.label in TARGET_CLASSES
    assert 0.0 <= pred.confidence <= 1.0
    assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-4


def test_predict_unknown_model_raises():
    with pytest.raises(ValueError):
        predict("hello", "", "not_a_real_model")


def test_predict_with_empty_diff_works(trained_models):
    if not trained_models:
        pytest.skip("no trained model: run `make train-baseline` first")
    pred = predict("add new feature for user profiles", "", trained_models[0])
    assert pred.label in TARGET_CLASSES
