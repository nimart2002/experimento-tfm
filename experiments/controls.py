"""Controles para el test composicional F4 -> F5 (GPT, 4 capas, 6.000 pasos, lr 1e-3).

    python -m experiments.controls                 # entrena lo que falte (15 GPT) y dibuja
    python -m experiments.controls --solo-figura   # solo vuelve a dibujar

Condiciones de entrenamiento (todas con el mismo número de registros):
    C1  F4 y F5 juntos solo en 2 categorías; en las otras 2, nunca.
    C2a Z siempre visible; F4 y F5 nunca juntos.
    C2b Z visible en la mitad de los registros; F4 y F5 nunca juntos.
Referencia: los GPT del test composicional original (checkpoints comp_gpt_observe_compositional_s*).

Prueba: F3 oculto, F4 y F5 visibles; predecir F5. Niveles de P(relación) = P(F5 = F4 ⊕ u ⊕ v):
    0,82  esquema con causa latente (Bayes)
    0,705 encadenar a través de F3 visible (0,82² + 0,18²)
    0,50  no usa F4
Con Z visible se mide además P(F5 = v ⊕ z) (óptimo 0,90).
"""
import json
import math
import random
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from gpt.model import GPT
from gpt.train import get_lr
from mundo.bayes import target_probs
from mundo.config import DataConfig, GPTConfig, TrainConfig
from mundo.controls import (Z, bayes_f5_given_z, build_control_tokenizer, get_batch_control,
                            make_observe_by_category, observe_for_test, observe_never_together,
                            split_categories)
from mundo.dataset import split_objects
from mundo.world import World

SEEDS = [0, 1, 2, 3, 4]
GPT_LAYERS = 4
GPT_TRAIN = dict(steps=6000, lr=1e-3, min_lr=1e-4)
OUT = Path("runs/controles.json")
CHAIN_F3 = 0.82 ** 2 + 0.18 ** 2          # 0,705


# ---------------------------------------------------------------- entrenamiento
def train_gpt(world, train_objs, tok, data_cfg, observe, p_show_z, seed, path):
    """Mismo bucle que gpt/train.py, con el formato de registros de los controles."""
    cfg = TrainConfig(seed=seed, **GPT_TRAIN)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = GPT(GPTConfig(vocab_size=tok.vocab_size, n_layer=GPT_LAYERS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    for step in range(cfg.steps):
        for group in optimizer.param_groups:
            group["lr"] = get_lr(step, cfg)
        x, y = get_batch_control(world, train_objs, tok, data_cfg, cfg.batch_size, rng,
                                 observe, p_show_z)
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        if step % 1000 == 0:
            print(f"    paso {step:5d}  pérdida {loss.item():.3f}", flush=True)
    model.save(path)
    return model.eval()


# ---------------------------------------------------------------- evaluación
def f5_metrics(net, test, tok, world):
    """P(relación), G45, P(F5 = v ⊕ z) y KL(Bayes || modelo) en la posición que predice F5."""
    x, zs = test                                             # entradas y z de cada ejemplo
    rows = [tok.decode(r.tolist()) for r in x]
    p5 = rows[0].index("F5")                                 # misma posición en todo el lote
    ids = [tok.stoi["0"], tok.stoi["1"]]
    with torch.no_grad():
        logits = torch.cat([net(x[i:i + 250])[0] for i in range(0, len(x), 250)])
    q = torch.softmax(logits[:, p5][:, ids], dim=1)[:, 1].tolist()

    rel, rel_z, kl, groups = [], [], [], {}
    for tokens, pm, obj_z in zip(rows, q, zs):
        category, f4 = tokens[2], int(tokens[tokens.index("F4") + 1])
        u, v = world.uv_of[category]
        if Z in tokens and tokens[tokens.index(Z) + 1] != "?":
            pb = bayes_f5_given_z(category, obj_z, world)
        else:
            plain = [t for i, t in enumerate(tokens) if not (t == Z or (i > 0 and tokens[i - 1] == Z))]
            pb = target_probs(plain, world)[plain.index("F5")]
        pm = min(max(pm, 1e-6), 1 - 1e-6)
        kl.append(pb * math.log(pb / pm) + (1 - pb) * math.log((1 - pb) / (1 - pm)))
        rel.append(pm if (f4 ^ u ^ v) == 1 else 1 - pm)
        rel_z.append(pm if (v ^ obj_z) == 1 else 1 - pm)
        groups.setdefault((category, f4), []).append(pm)
    cats = sorted({c for c, _ in groups})
    g45 = sum((-1) ** (world.uv_of[c][0] ^ world.uv_of[c][1])
              * (statistics.mean(groups[(c, 1)]) - statistics.mean(groups[(c, 0)])) for c in cats) / len(cats)
    mean = statistics.mean
    return {"relation": mean(rel), "g45": g45, "rel_z": mean(rel_z), "kl": mean(kl)}


def make_test(world, objects, tok, data_cfg, p_show_z, seed=30_000, n=2000):
    """Conjunto de prueba (x, zs): zs es el z de cada ejemplo, solo para medir P(F5 = v ⊕ z)."""
    rng = random.Random(seed)
    picked = []

    def observe(cfg, r, obj):
        picked.append(obj.z)
        return observe_for_test(cfg, r, obj)

    x, _ = get_batch_control(world, objects, tok, data_cfg, n, rng, observe, p_show_z)
    return x, picked


# ---------------------------------------------------------------- experimento
def run_all():
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    data_cfg = DataConfig()
    world = World(seed=data_cfg.world_seed)
    tok = build_control_tokenizer(world.cfg)
    train_objs, test_objs = split_objects(world, data_cfg)
    together, held_out = split_categories(world)
    print(f"Control 1: F4 y F5 juntos en {together}; se prueba en {held_out}")
    held_objs = [o for o in test_objs if o.category in held_out]
    tog_objs = [o for o in test_objs if o.category in together]

    tests = {
        "todas":         make_test(world, test_objs, tok, data_cfg, None),
        "reservadas":    make_test(world, held_objs, tok, data_cfg, None),
        "con F4-F5":     make_test(world, tog_objs, tok, data_cfg, None),
        "Z visible":     make_test(world, test_objs, tok, data_cfg, 1.0),
        "Z oculto":      make_test(world, test_objs, tok, data_cfg, 0.0),
    }
    conditions = {   # nombre: (observación, prob. de ver Z, pruebas, prefijo del checkpoint)
        "Original (nunca juntos)": (None, None, ["todas", "reservadas"], "comp_gpt_observe_compositional"),
        "C1: juntos en 2 categorías": (make_observe_by_category(together), None,
                                       ["reservadas", "con F4-F5"], "ctrl_c1"),
        "C2a: Z siempre visible": (observe_never_together, 1.0, ["Z visible"], "ctrl_c2a"),
        "C2b: Z visible a medias": (observe_never_together, 0.5, ["Z oculto", "Z visible"], "ctrl_c2b"),
    }
    for name, (observe, p_z, test_names, prefix) in conditions.items():
        for s in SEEDS:
            keys = [f"{name} | {t} | semilla {s}" for t in test_names]
            if all(k in results for k in keys):
                continue
            path = f"checkpoints/{prefix}_s{s}.pt"
            if observe is None or Path(path).exists():
                net = GPT.load(path).eval()
            else:
                print(f"Entrenando {name}, semilla {s}...", flush=True)
                net = train_gpt(world, train_objs, tok, data_cfg, observe, p_z, s, path)
            for t, k in zip(test_names, keys):
                results[k] = f5_metrics(net, tests[t], tok, world)
                print(f"  {k}: P(relación) = {results[k]['relation']:.3f}", flush=True)
            OUT.parent.mkdir(exist_ok=True)
            OUT.write_text(json.dumps(results, indent=1))
    return results


def groups_of(results):
    """[(condición, prueba)] en el orden en que aparecen."""
    seen = []
    for k in results:
        g = tuple(k.split(" | ")[:2])
        if g not in seen:
            seen.append(g)
    return seen


def values(results, group, metric):
    return [v[metric] for k, v in results.items() if tuple(k.split(" | ")[:2]) == group]


def print_table(results):
    print(f"\n{'condición':<28}{'prueba':<12}{'P(relación)':>16}{'G45':>16}{'P(F5=v⊕z)':>16}{'KL':>10}")
    for g in groups_of(results):
        cells = []
        for metric in ("relation", "g45", "rel_z"):
            v = values(results, g, metric)
            cells.append(f"{statistics.mean(v):.3f} ± {statistics.stdev(v):.3f}")
        kl = statistics.mean(values(results, g, "kl"))
        print(f"{g[0]:<28}{g[1]:<12}{cells[0]:>16}{cells[1]:>16}{cells[2]:>16}{kl:>10.3f}")
    print(f"\nNiveles: 0,82 esquema con z | {CHAIN_F3:.3f} encadenar por F3 | 0,50 no usa F4")


def plot(results):
    groups = groups_of(results)
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, g in enumerate(groups):
        v = values(results, g, "relation")
        ax.scatter([i] * len(v), v, s=50, color="#2a6fdb", alpha=0.85, edgecolor="white", zorder=3)
        ax.plot([i - 0.25, i + 0.25], [statistics.mean(v)] * 2, color="#2a6fdb", lw=2.5)
    for y, label, style in ((0.82, "esquema con z (0,82)", "--"), (CHAIN_F3, "encadenar por F3 (0,705)", "-."),
                            (0.5, "no usa F4 (0,50)", ":")):
        ax.axhline(y, color="#6a6a6a", lw=1.2, ls=style)
        ax.text(len(groups) - 0.45, y, " " + label, va="bottom", fontsize=9, color="#4a4a4a")
    labels = [c.replace(": ", ":\n").replace(" (", "\n(") + f"\n[prueba: {t}]" for c, t in groups]
    ax.set_xticks(range(len(groups)), labels, fontsize=8)
    ax.set_xlim(-0.6, len(groups) + 1.2)
    ax.set_ylabel("P(relación)")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Controles del test composicional (GPT): cada punto es una semilla; raya = media",
                 fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig("runs/controles.png", dpi=150)
    print("Figura guardada en runs/controles.png")


if __name__ == "__main__":
    results = json.loads(OUT.read_text()) if "--solo-figura" in sys.argv else run_all()
    print_table(results)
    plot(results)