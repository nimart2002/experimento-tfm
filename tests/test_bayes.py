"""Tests del observador bayesiano (paso 5)."""
import random

import pytest

from mundo.bayes import posterior, predict, target_probs
from mundo.dataset import encode_example
from alcove.model import PRED_POS
from mundo.records import build_record_tokenizer
from mundo.world import World


@pytest.fixture(scope="module")
def world():
    return World(seed=0)


def test_relational_feature_0_82(world):
    c = world.name_of[(0, 0)]                    # u = 0: F4 tiende a copiar F3
    assert predict("F4", {"CAT": c, "F3": 1}, world) == pytest.approx(0.82)
    assert predict("F4", {"CAT": c, "F3": 0}, world) == pytest.approx(0.18)
    assert predict("F4", {"CAT": c}, world) == pytest.approx(0.5)


def test_posterior_is_a_distribution(world):
    post = posterior({"CAT": world.name_of[(1, 0)], "F3": 1, "F4": 0}, world)
    assert len(post) == 8 and sum(post) == pytest.approx(1.0)
    assert all(p >= 0 for p in post)


def test_bayes_agrees_with_simulation(world):
    """P(Y1 = 1 | c, F3, F4, F5, a) de Bayes coincide con la frecuencia simulada."""
    sim = World(seed=123)
    rng = random.Random(0)
    c = sim.name_of[(0, 1)]
    hits = total = 0
    for _ in range(60_000):
        obj = sim.sample_object()
        if obj.category != c or obj.x[2:5] != (1, 0, 0):
            continue
        enc = sim.sample_encounter(obj, action=1, rng=rng)
        hits += enc.y[0]
        total += 1
    ev = {"CAT": c, "F3": 1, "F4": 0, "F5": 0, "ACT": 1}
    assert total > 500
    assert hits / total == pytest.approx(predict("Y1", ev, sim), abs=0.03)


def test_target_probs_positions_match_model(world):
    tok = build_record_tokenizer(world.cfg)
    obj = world.sample_object()
    x, _ = encode_example(tok, obj, world.sample_encounter(obj))
    probs = target_probs(tok.decode(x), world)
    assert sorted(probs) == sorted(PRED_POS)
    assert all(0.0 < p < 1.0 for p in probs.values())


def test_hidden_values_are_ignored(world):
    tok = build_record_tokenizer(world.cfg)
    obj = world.sample_object()
    enc = world.sample_encounter(obj)
    x_full, _ = encode_example(tok, obj, enc)
    x_hide, _ = encode_example(tok, obj, enc, observed=(True, True, False, True, True, True))
    p_full = target_probs(tok.decode(x_full), world)
    p_hide = target_probs(tok.decode(x_hide), world)
    f3_pos = tok.decode(x_full).index("F3")
    assert p_full[f3_pos] == pytest.approx(p_hide[f3_pos])     # antes de F3: nada cambia
    f4_pos = tok.decode(x_full).index("F4")
    assert p_full[f4_pos] != pytest.approx(p_hide[f4_pos])     # F4 sí dependía de F3




def test_field_losses(world):
    """F3 y F6 no se pueden predecir (prob. 1/2): Bayes pierde exactamente ln 2."""
    import math
    from mundo.bayes import field_losses
    from mundo.config import DataConfig
    from mundo.dataset import get_batch
    from mundo.records import FEATURES, OUTCOMES

    tok = build_record_tokenizer(world.cfg)
    objs = [world.sample_object() for _ in range(50)]
    x, y = get_batch(world, objs, tok, DataConfig(), 200, random.Random(0))
    losses = field_losses(world, tok, x, y)
    assert set(losses) == set(FEATURES + OUTCOMES)
    assert losses["F3"] == pytest.approx(math.log(2))
    assert losses["F6"] == pytest.approx(math.log(2))