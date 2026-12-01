"""Tests del entrenamiento de ALCOVE (paso 4)."""
import math

import pytest

from mundo.config import AlcoveConfig, DataConfig
from alcove.train import train_alcove

SMALL = DataConfig(n_train_objects=200, n_test_objects=100)


def test_history_starts_at_ln2():
    cfg = AlcoveConfig(records_per_object=1, steps=10, eval_every=5, n_eval=100)
    _, history = train_alcove(SMALL, cfg, verbose=False)
    assert [h["step"] for h in history] == [0, 5, 10]
    assert history[0]["test"] == pytest.approx(math.log(2), abs=1e-6)


def test_attention_stays_nonnegative():
    cfg = AlcoveConfig(records_per_object=1, steps=30, eval_every=1000, n_eval=50, lr_alpha=5.0)
    model, _ = train_alcove(SMALL, cfg, verbose=False)
    assert (model.alpha >= 0).all()


def test_short_training_learns():
    cfg = AlcoveConfig(records_per_object=2, steps=500, eval_every=500, n_eval=300)
    _, history = train_alcove(SMALL, cfg, verbose=False)
    assert history[-1]["test"] < 0.55