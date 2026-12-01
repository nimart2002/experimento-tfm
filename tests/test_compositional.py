"""Tests del test composicional (paso 8)."""
import random

import pytest

from mundo.bayes import target_probs
from mundo.compositional import (f5_metrics, get_batch_with, observe_compositional,
                                  observe_test)
from mundo.config import DataConfig
from mundo.dataset import get_batch, sample_observed, split_objects
from alcove.model import PRED_POS, TARGET_NAMES
from mundo.records import build_record_tokenizer
from mundo.world import World


@pytest.fixture(scope="module")
def setup():
    cfg = DataConfig(n_train_objects=100, n_test_objects=200)
    world = World(seed=cfg.world_seed)
    tok = build_record_tokenizer(world.cfg)
    train, test = split_objects(world, cfg)
    return cfg, world, tok, train, test


def test_compositional_mask_never_shows_f4_and_f5_together(setup):
    cfg, *_ = setup
    rng = random.Random(0)
    masks = [observe_compositional(cfg, rng) for _ in range(5000)]
    assert not any(m[3] and m[4] for m in masks)
    assert any(m[3] for m in masks) and any(m[4] for m in masks)   # pero cada uno sí aparece


def test_test_mask(setup):
    cfg, *_ = setup
    rng = random.Random(0)
    for _ in range(100):
        m = observe_test(cfg, rng)
        assert (m[2], m[3], m[4]) == (False, True, True)


def test_get_batch_with_standard_mask_equals_get_batch(setup):
    """Con la máscara estándar, get_batch_with da EXACTAMENTE los mismos lotes que get_batch."""
    cfg, world, tok, train, test = setup
    x1, y1 = get_batch(world, train, tok, cfg, 32, random.Random(7))
    x2, y2 = get_batch_with(world, train, tok, cfg, 32, random.Random(7), sample_observed)
    assert (x1 == x2).all() and (y1 == y2).all()


def test_bayes_reaches_the_exact_values(setup):
    """Con las probabilidades de Bayes: relación = 0,82, G45 = 0,64 y KL = 0."""
    cfg, world, tok, train, test = setup
    x, _ = get_batch_with(world, test, tok, cfg, 800, random.Random(1), observe_test)
    p5 = PRED_POS[TARGET_NAMES.index("F5")]
    p_bayes = [target_probs(tok.decode(row.tolist()), world)[p5] for row in x]
    m = f5_metrics(p_bayes, p_bayes, x, world, tok)
    assert m["relation"] == pytest.approx(0.82)
    assert m["g45"] == pytest.approx(0.64)
    assert m["kl"] == pytest.approx(0.0, abs=1e-9)
    m0 = f5_metrics([0.5] * len(x), p_bayes, x, world, tok)
    assert m0["relation"] == pytest.approx(0.5) and m0["g45"] == pytest.approx(0.0)