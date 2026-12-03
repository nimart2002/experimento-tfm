"""Ensayo literal: qué tokens ve el GPT en el entrenamiento composicional y en la prueba que falla.

    python -m experiments.ensayo_literal

Muestra tres cosas:
  1. Un registro de ENTRENAMIENTO (condición composicional), token a token, con su objetivo.
  2. Cuántas veces, en 100.000 registros de entrenamiento, el valor de F5 es objetivo de la
     pérdida con F4 visible (y con F4 oculto).
  3. Un registro de PRUEBA: P(F5 = 1) según Bayes y según los GPT composicionales, con F4 tal
     como es y con F4 cambiado (si el modelo usa F4, la predicción debe cambiar).
Además mide si el GPT usa F4 para predecir Y1 cuando F3 está oculto:
    Y1 = u ⊕ z ⊕ a ⊕ ν1 y F4 = u ⊕ z ⊕ n4  =>  P(Y1 = F4 ⊕ a) = 0,82
"""
import random
from collections import Counter

import torch

from alcove.model import PRED_POS, TARGET_NAMES
from gpt.model import GPT
from mundo.bayes import target_probs
from mundo.compositional import get_batch_with, observe_compositional, observe_test
from mundo.config import DataConfig
from mundo.dataset import IGNORE, split_objects
from mundo.records import build_record_tokenizer
from mundo.world import World

SEEDS = [0, 1, 2, 3, 4]
CKPT = "checkpoints/comp_gpt_observe_compositional_s{}.pt"


def observe_f4_only(cfg, rng):
    """Máscara para la parte 4: F3 y F5 ocultos, F4 visible (así z solo puede venir de F4)."""
    observed = list(observe_test(cfg, rng))
    observed[4] = False
    return tuple(observed)


def show_record(x, y, tok):
    print(f"  {'pos':>3}  {'entrada':>7}  ->  objetivo")
    for t in range(len(x)):
        tgt = y[t]
        print(f"  {t:>3}  {tok.itos[x[t]]:>7}  ->  {tok.itos[tgt] if tgt != IGNORE else '(ignorado)'}")


def p_one(net, x, pos, tok):
    """P(valor = 1) en la posición pos, normalizada entre '0' y '1'."""
    with torch.no_grad():
        logits = net(x)[0][:, pos][:, [tok.stoi["0"], tok.stoi["1"]]]
    return torch.softmax(logits, dim=1)[:, 1]


def main():
    cfg = DataConfig()
    world = World(seed=cfg.world_seed)
    tok = build_record_tokenizer(world.cfg)
    train_objs, test_objs = split_objects(world, cfg)
    nets = {s: GPT.load(CKPT.format(s)).eval() for s in SEEDS}
    p5 = PRED_POS[TARGET_NAMES.index("F5")]          # posición que predice el valor de F5

    # 1. Un registro de entrenamiento composicional (buscamos uno con F4 visible)
    rng = random.Random(1)
    while True:
        x, y = get_batch_with(world, train_objs, tok, cfg, 1, rng, observe_compositional)
        tokens = tok.decode(x[0].tolist())
        if tokens[tokens.index("F4") + 1] != "?":
            break
    print("1. ENTRENAMIENTO (composicional), un registro con F4 visible:")
    show_record(x[0].tolist(), y[0].tolist(), tok)

    # 2. ¿Cuándo es F5 objetivo de la pérdida?
    rng = random.Random(2)
    x, y = get_batch_with(world, train_objs, tok, cfg, 100_000, rng, observe_compositional)
    count = Counter()
    for row_x, row_y in zip(x.tolist(), y.tolist()):
        f4 = tok.itos[row_x[row_x.index(tok.stoi["F4"]) + 1]]
        count[("F4 visible" if f4 != "?" else "F4 oculto", row_y[p5] != IGNORE)] += 1
    print("\n2. En 100.000 registros de entrenamiento: ¿es el valor de F5 objetivo de la pérdida?")
    for f4 in ["F4 visible", "F4 oculto"]:
        print(f"   {f4:>10}: objetivo {count[(f4, True)]:>6}   ignorado {count[(f4, False)]:>6}")

    # 3. Un registro de prueba y lo que predice cada modelo
    rng = random.Random(30_000)
    x, _ = get_batch_with(world, test_objs, tok, cfg, 1, rng, observe_test)
    tokens = tok.decode(x[0].tolist())
    i4 = tokens.index("F4") + 1
    swapped = x.clone()
    swapped[0, i4] = tok.stoi["1" if tokens[i4] == "0" else "0"]
    u, v = world.uv_of[tokens[2]]
    print("\n3. PRUEBA:", " ".join(tokens[:p5 + 1]), "  <- predecir el valor de F5")
    print(f"   (u, v) = ({u}, {v});  relación: F5 = F4 ⊕ u ⊕ v = {int(tokens[i4]) ^ u ^ v} con prob. 0,82")
    print(f"   Bayes:        P(F5=1) = {target_probs(tokens, world)[p5]:.3f}")
    for s, net in nets.items():
        print(f"   GPT semilla {s}: P(F5=1) = {p_one(net, x, p5, tok).item():.3f}"
              f"   con F4 cambiado: {p_one(net, swapped, p5, tok).item():.3f}")

    # 4. ¿Usa F4 para inferir z al predecir Y1? (F3 oculto, F4 visible)
    pos_y1 = PRED_POS[TARGET_NAMES.index("Y1")]
    x, _ = get_batch_with(world, test_objs, tok, cfg, 2000, random.Random(40_000), observe_f4_only)
    print("\n4. Con F3 y F5 ocultos y F4 visible: P(relación) media en 2.000 ejemplos de prueba (óptimo 0,82; 0,50 = no usa F4)")
    f4 = x[:, i4]
    act = x[:, tok.decode(x[0].tolist()).index("ACT") + 1]
    f4_bit = (f4 == tok.stoi["1"]).float()
    a_bit = (act == tok.stoi["1"]).float()
    uv = torch.tensor([[*world.uv_of[tok.itos[c]]] for c in x[:, 2].tolist()], dtype=torch.float)
    rel_y1 = (f4_bit + a_bit) % 2                      # Y1 = F4 ⊕ a
    rel_f5 = (f4_bit + uv[:, 0] + uv[:, 1]) % 2        # F5 = F4 ⊕ u ⊕ v
    for s, net in nets.items():
        q1 = p_one(net, x, pos_y1, tok)
        q5 = p_one(net, x, p5, tok)
        r1 = torch.where(rel_y1 == 1, q1, 1 - q1).mean().item()
        r5 = torch.where(rel_f5 == 1, q5, 1 - q5).mean().item()
        print(f"   GPT semilla {s}:  Y1 = F4 ⊕ a: {r1:.3f}    F5 = F4 ⊕ u ⊕ v: {r5:.3f}")


if __name__ == "__main__":
    main()