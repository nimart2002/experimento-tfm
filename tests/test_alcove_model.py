"""Tests del modelo ALCOVE (paso 3)."""
import math
import random

import pytest
import torch

from mundo.config import AlcoveConfig, DataConfig
from mundo.dataset import encode_example, get_batch, split_objects
from alcove.model import DIM_NAMES, PRED_POS, TARGET_NAMES, VALUE_POS, Alcove, build_memory
from mundo.records import UNK, build_record_tokenizer
from mundo.world import World


@pytest.fixture
def setup():
    data_cfg = DataConfig(n_train_objects=50, n_test_objects=20)
    world = World(seed=data_cfg.world_seed)
    tok = build_record_tokenizer(world.cfg)
    train, test = split_objects(world, data_cfg)
    memory = build_memory(world, train, tok, data_cfg, 2, random.Random(1))
    model = Alcove(memory, tok, AlcoveConfig())
    return data_cfg, world, tok, train, test, memory, model


def test_layout_matches_records(setup):
    """Delante de cada posición de VALUE_POS está el nombre de su dimensión."""
    data_cfg, world, tok, train, test, memory, model = setup
    x, _ = encode_example(tok, train[0], world.sample_encounter(train[0]))
    tokens = tok.decode(x)
    for name, pos in zip(DIM_NAMES, VALUE_POS):
        assert tokens[pos - 1] == name


def test_memory_shape(setup):
    """50 objetos x 2 registros = 100 ejemplares de 21 tokens."""
    data_cfg, world, tok, train, test, memory, model = setup
    assert memory.shape == (100, 21)
    assert model.h.shape == (100, len(DIM_NAMES))


def test_initial_loss_is_ln2(setup):
    """Con w = 0 las dos respuestas son igual de probables: pérdida = ln 2."""
    data_cfg, world, tok, train, test, memory, model = setup
    x, y = get_batch(world, train, tok, data_cfg, 16, random.Random(0))
    _, loss = model(x, y)
    assert abs(loss.item() - math.log(2)) < 1e-6


def test_identical_record_has_activation_one(setup):
    """Un ejemplar idéntico a la pista está a distancia 0: activación 1 en todas las tareas."""
    data_cfg, world, tok, train, test, memory, model = setup
    a = model.hidden(memory[:1])            # la pista es el propio ejemplar 0
    assert torch.allclose(a[:, 0, 0], torch.ones(len(TARGET_NAMES)))


def test_unknown_values_do_not_count(setup):
    """Cambiar un valor por "?" en la pista no puede alejarla de ningún ejemplar."""
    data_cfg, world, tok, train, test, memory, model = setup
    q = memory[:1].clone()
    q[0, VALUE_POS[DIM_NAMES.index("F3")]] = tok.stoi[UNK]
    assert (model.hidden(q) >= model.hidden(memory[:1]) - 1e-7).all()


def test_causal(setup):
    """Cambiar Y2 no altera ninguna predicción; cambiar F4 no altera F1..F4."""
    data_cfg, world, tok, train, test, memory, model = setup
    torch.manual_seed(0)
    with torch.no_grad():
        model.w.normal_()                     # pesos al azar para que haya algo que comparar
    x, _ = get_batch(world, test, tok, data_cfg, 8, random.Random(3))
    flip = {tok.stoi["0"]: tok.stoi["1"], tok.stoi["1"]: tok.stoi["0"]}

    def flipped(x, dim):
        x2 = x.clone()
        col = x2[:, VALUE_POS[DIM_NAMES.index(dim)]]
        x2[:, VALUE_POS[DIM_NAMES.index(dim)]] = torch.tensor([flip.get(v.item(), v.item()) for v in col])
        return x2

    logits, _ = model(x)
    logits_y2, _ = model(flipped(x, "Y2"))
    assert torch.allclose(logits, logits_y2)
    logits_f4, _ = model(flipped(x, "F4"))
    for name, p in zip(TARGET_NAMES, PRED_POS):
        if name in ("F1", "F2", "F3", "F4"):
            assert torch.allclose(logits[:, p], logits_f4[:, p])