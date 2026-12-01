"""Entrenamiento y evaluación de ALCOVE con la misma corriente de datos que el GPT.

    python -m alcove.train
"""
import random

import torch
import torch.nn.functional as F

from mundo.compositional import get_batch_with                                   # ← línea nueva
from mundo.config import AlcoveConfig, DataConfig
from mundo.dataset import IGNORE, get_batch, sample_observed, split_objects      # ← añade sample_observed
from alcove.model import DIM_NAMES, PRED_POS, TARGET_NAMES, Alcove, build_memory
from mundo.records import build_record_tokenizer
from mundo.world import World

def make_eval_sets(world, train_objs, test_objs, tok, data_cfg, cfg):
    """Conjuntos de evaluación fijos: objetos de entrenamiento y objetos de prueba."""
    eval_rng = random.Random(10_000 + cfg.seed)
    train_set = get_batch(world, train_objs, tok, data_cfg, cfg.n_eval, eval_rng)
    test_set = get_batch(world, test_objs, tok, data_cfg, cfg.n_eval, eval_rng)
    return train_set, test_set

@torch.no_grad()
def evaluate(model, x, y, chunk):
    """Pérdida media total y por campo objetivo (en nats, como la del GPT)."""
    sums = {name: [0.0, 0] for name in TARGET_NAMES}
    for i in range(0, len(x), chunk):
        logits, _ = model(x[i:i + chunk])
        yy = y[i:i + chunk]
        for name, p in zip(TARGET_NAMES, PRED_POS):
            keep = yy[:, p] != IGNORE
            if keep.any():
                loss = F.cross_entropy(logits[:, p][keep], yy[:, p][keep], reduction="sum")
                sums[name][0] += loss.item()
                sums[name][1] += keep.sum().item()
    per_field = {name: s / max(n, 1) for name, (s, n) in sums.items()}
    total = sum(s for s, _ in sums.values()) / sum(n for _, n in sums.values())
    return total, per_field


def train_alcove(data_cfg: DataConfig = None, cfg: AlcoveConfig = None, verbose=True, observe=sample_observed):
    data_cfg = data_cfg if data_cfg is not None else DataConfig()
    cfg = cfg if cfg is not None else AlcoveConfig()

    # El mismo mundo y la misma separación por objeto que el GPT.
    world = World(seed=data_cfg.world_seed)
    tok = build_record_tokenizer(world.cfg)
    train_objs, test_objs = split_objects(world, data_cfg)

    memory = build_memory(world, train_objs, tok, data_cfg, cfg.records_per_object,
                          random.Random(cfg.memory_seed), observe)
    model = Alcove(memory, tok, cfg)
    opt = torch.optim.SGD([
        {"params": [model.w], "lr": cfg.lr_w},
        {"params": [model.alpha], "lr": cfg.lr_alpha},
    ])

    # Conjuntos de evaluación fijos: objetos de entrenamiento y objetos de prueba.
    (x_tr, y_tr), (x_te, y_te) = make_eval_sets(world, train_objs, test_objs, tok, data_cfg, cfg)
    rng = random.Random(cfg.seed)
    history = []
    for step in range(cfg.steps + 1):
        if step % cfg.eval_every == 0:
            loss_tr, _ = evaluate(model, x_tr, y_tr, cfg.eval_chunk)
            loss_te, per_field = evaluate(model, x_te, y_te, cfg.eval_chunk)
            history.append({"step": step, "train": loss_tr, "test": loss_te,
                            "fields": per_field})
            if verbose:
                fields = " ".join(f"{n} {v:.3f}" for n, v in per_field.items())
                print(f"paso {step:5d} | entrenamiento {loss_tr:.3f} | prueba {loss_te:.3f} | {fields}")
        if step == cfg.steps:
            break
        x, y = get_batch_with(world, train_objs, tok, data_cfg, cfg.batch_size, rng, observe)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.clamp_attention()
    return model, history


def print_attention(model):
    """Tabla de atención aprendida: filas = tarea, columnas = dimensión."""
    print("\nAtención aprendida (· = dimensión posterior al campo, no se usa):")
    print("      " + " ".join(f"{d:>5}" for d in DIM_NAMES))
    alpha = model.alpha.detach()
    for t, name in enumerate(TARGET_NAMES):
        cells = [f"{alpha[t, d].item():5.2f}" if model.allowed[t, d] else "    ·"
                 for d in range(len(DIM_NAMES))]
        print(f"  {name:>3} " + " ".join(cells))


if __name__ == "__main__":
    model, history = train_alcove()
    print(f"\nNodos ocultos (ejemplares): {model.h.shape[0]}")
    print_attention(model)