import random

from mundo.config import DataConfig
from mundo.controls import (Z, bayes_f5_given_z, build_control_tokenizer, format_control,
                            get_batch_control, make_observe_by_category, observe_never_together,
                            split_categories)
from mundo.dataset import IGNORE, split_objects
from mundo.records import build_record_tokenizer
from mundo.world import World

CFG = DataConfig()
WORLD = World(seed=CFG.world_seed)
TRAIN, TEST = split_objects(WORLD, CFG)


def test_tokenizer_keeps_old_ids():
    """El token Z va al final: los números de los tokens de siempre no cambian."""
    old, new = build_record_tokenizer(WORLD.cfg), build_control_tokenizer(WORLD.cfg)
    assert new.vocab[:old.vocab_size] == old.vocab
    assert new.vocab[-1] == Z


def test_z_token_position_and_value():
    obj = TRAIN[0]
    enc = WORLD.sample_encounter(obj, rng=random.Random(0))
    tokens = format_control(obj, enc, (True,) * 6, show_z=True)
    assert tokens[3:5] == [Z, str(obj.z)]
    assert format_control(obj, enc, (True,) * 6, show_z=False)[3:5] == [Z, "?"]
    assert Z not in format_control(obj, enc, (True,) * 6, show_z=None)


def test_z_is_not_a_target():
    """Con o sin Z, se entrenan exactamente las mismas predicciones."""
    tok = build_control_tokenizer(WORLD.cfg)
    rng = random.Random(1)
    x, y = get_batch_control(WORLD, TRAIN, tok, CFG, 200, rng, observe_never_together, 1.0)
    for row_x, row_y in zip(x.tolist(), y.tolist()):
        z_pos = row_x.index(tok.stoi[Z])
        assert row_y[z_pos] == IGNORE                 # el valor de Z no se predice
    assert x.shape[1] == 23                           # 24 tokens menos el último


def test_control_1_never_together_in_held_out():
    together, held_out = split_categories(WORLD)
    parities = {WORLD.uv_of[c][0] ^ WORLD.uv_of[c][1] for c in together}
    assert parities == {0, 1} and len(held_out) == 2
    observe = make_observe_by_category(together)
    rng = random.Random(2)
    seen_together = {c: False for c in WORLD.cfg.category_names}
    for _ in range(5000):
        obj = rng.choice(TRAIN)
        obs = observe(CFG, rng, obj)
        if obs[3] and obs[4]:
            seen_together[obj.category] = True
    assert all(seen_together[c] for c in together)
    assert not any(seen_together[c] for c in held_out)


def test_bayes_given_z():
    for c in WORLD.cfg.category_names:
        _, v = WORLD.uv_of[c]
        for z in (0, 1):
            p = bayes_f5_given_z(c, z, WORLD)
            assert abs(p - (0.9 if v ^ z else 0.1)) < 1e-12