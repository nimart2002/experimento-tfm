"""Paso 8: test composicional F4 -> F5 con ALCOVE.

    python -m experiments.compositional

Entrena dos ALCOVE que solo se diferencian en qué se observa a la vez en entrenamiento:
    - estándar:      F4 y F5 a veces se ven juntos (la relación F4-F5 se puede memorizar);
    - composicional: F4 y F5 NUNCA se ven juntos (hay que combinar F3-F4 y F3-F5).
Los dos se evalúan igual: F3 oculto, F4 visible, predecir F5.
"""
import json
import random
from pathlib import Path

import torch

from mundo.bayes import target_probs
from mundo.compositional import f5_metrics, get_batch_with, observe_compositional, observe_test
from mundo.config import AlcoveConfig, DataConfig
from mundo.dataset import sample_observed, split_objects
from alcove.model import DIM_NAMES, PRED_POS, TARGET_NAMES
from mundo.records import build_record_tokenizer
from alcove.train import train_alcove
from mundo.world import World

CONDITIONS = {
    "estandar": ("Estándar (F4 y F5 juntos)", sample_observed),
    "composicional": ("Composicional (nunca juntos)", observe_compositional),
}


def model_f5_probs(model, x, tok, chunk=250):
    p = PRED_POS[TARGET_NAMES.index("F5")]
    ids = [tok.stoi["0"], tok.stoi["1"]]
    with torch.no_grad():
        logits = torch.cat([model(x[i:i + chunk])[0] for i in range(0, len(x), chunk)])
    return torch.softmax(logits[:, p][:, ids], dim=1)[:, 1].tolist()


if __name__ == "__main__":
    data_cfg, cfg = DataConfig(), AlcoveConfig()
    world = World(seed=data_cfg.world_seed)
    tok = build_record_tokenizer(world.cfg)
    _, test_objs = split_objects(world, data_cfg)
    x, _ = get_batch_with(world, test_objs, tok, data_cfg, 2000, random.Random(30_000), observe_test)

    p5 = PRED_POS[TARGET_NAMES.index("F5")]
    p_bayes = [target_probs(tok.decode(row.tolist()), world)[p5] for row in x]

    rows = {"Bayes (óptimo)": f5_metrics(p_bayes, p_bayes, x, world, tok),
            "Sin composición (P = 0,5)": f5_metrics([0.5] * len(x), p_bayes, x, world, tok)}
    attention = {}
    for name, (label, observe) in CONDITIONS.items():
        print(f"Entrenando ALCOVE: {label}...")
        model, _ = train_alcove(data_cfg, cfg, verbose=False, observe=observe)
        rows[f"ALCOVE: {label}"] = f5_metrics(model_f5_probs(model, x, tok), p_bayes, x, world, tok)
        attention[label] = model.alpha.detach()[TARGET_NAMES.index("F5"), :5].tolist()

    print(f"\n{'':<42} {'P(relación)':>11} {'G45':>7} {'KL F5':>7}")
    for label, r in rows.items():
        print(f"{label:<42} {r['relation']:11.3f} {r['g45']:7.3f} {r['kl']:7.4f}")

    print("\nAtención para predecir F5:")
    print(f"{'':<32}" + " ".join(f"{d:>5}" for d in DIM_NAMES[:5]))
    for label, a in attention.items():
        print(f"{label:<32}" + " ".join(f"{v:5.2f}" for v in a))

    Path("runs").mkdir(exist_ok=True)
    Path("runs/composicional.json").write_text(json.dumps({"metrics": rows, "attention_F5": attention}, indent=1))