"""Test composicional F4 -> F5 con el GPT y con ALCOVE, varias semillas.

    python -m experiments.compositional                 # entrena lo que falte (~50 min) y dibuja
    python -m experiments.compositional --solo-figura   # solo vuelve a dibujar

Cada modelo se entrena en dos condiciones que solo difieren en qué se observa a la vez:
    - estándar:      F4 y F5 a veces se ven juntos (la relación F4-F5 se puede memorizar);
    - composicional: F4 y F5 NUNCA se ven juntos (hay que combinar F3-F4 y F3-F5).
Todos se evalúan en los mismos 2.000 ejemplos: F3 oculto, F4 visible, predecir F5.
    Óptimo (esquema con causa latente): P(relación) = 0,82, G45 = 0,64
    Sin composición (ignora F4):         P(relación) = 0,50, G45 = 0

Es reanudable: guarda cada ejecución en runs/composicional.json en cuanto termina.
"""
import json
import random
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from alcove.model import PRED_POS, TARGET_NAMES
from alcove.train import train_alcove
from gpt.train import train
from mundo.bayes import target_probs
from mundo.compositional import f5_metrics, get_batch_with, observe_compositional, observe_test
from mundo.config import AlcoveConfig, DataConfig, GPTConfig, TrainConfig
from mundo.dataset import sample_observed, split_objects
from mundo.records import build_record_tokenizer
from mundo.world import World

SEEDS = [0, 1, 2, 3, 4]
CONDITIONS = {"estándar": sample_observed, "composicional": observe_compositional}
MODELS = ["GPT", "ALCOVE"]
OUT = Path("runs/composicional.json")
COLORS = {"GPT": "#f47230", "ALCOVE": "#257de0"}

# Configuración del GPT elegida en el barrido: aprende F4, F5 e Y2 en todas las semillas.
GPT_LAYERS = 4
GPT_TRAIN = dict(steps=6000, lr=1e-3, min_lr=1e-4)


def train_model(model, observe, seed, data_cfg, vocab_size):
    if model == "GPT":
        cfg = TrainConfig(seed=seed, out_path=f"checkpoints/comp_gpt_{observe.__name__}_s{seed}.pt",
                          **GPT_TRAIN)
        net, _ = train(data_cfg, GPTConfig(vocab_size=vocab_size, n_layer=GPT_LAYERS), cfg,
                       verbose=False, observe=observe)
    else:
        net, _ = train_alcove(data_cfg, AlcoveConfig(seed=seed, memory_seed=seed + 1),
                              verbose=False, observe=observe)
    return net


def f5_probs(net, x, tok, chunk=250):
    """P(F5 = 1) según el modelo, normalizada entre los tokens '0' y '1'."""
    p = PRED_POS[TARGET_NAMES.index("F5")]          # misma posición en el GPT y en ALCOVE
    ids = [tok.stoi["0"], tok.stoi["1"]]
    net.eval()
    with torch.no_grad():
        logits = torch.cat([net(x[i:i + chunk])[0] for i in range(0, len(x), chunk)])
    return torch.softmax(logits[:, p][:, ids], dim=1)[:, 1].tolist()


def run_all():
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    data_cfg = DataConfig()
    world = World(seed=data_cfg.world_seed)
    tok = build_record_tokenizer(world.cfg)
    _, test_objs = split_objects(world, data_cfg)
    x, _ = get_batch_with(world, test_objs, tok, data_cfg, 2000, random.Random(30_000), observe_test)
    p5 = PRED_POS[TARGET_NAMES.index("F5")]
    p_bayes = [target_probs(tok.decode(row.tolist()), world)[p5] for row in x]

    results["referencias"] = {
        "Bayes": f5_metrics(p_bayes, p_bayes, x, world, tok),
        "Sin composición": f5_metrics([0.5] * len(x), p_bayes, x, world, tok),
    }
    for model in MODELS:
        for cond, observe in CONDITIONS.items():
            for s in SEEDS:
                key = f"{model} | {cond} | semilla {s}"
                if key in results:
                    continue                                 # ya hecha: se salta
                print(f"Entrenando {key}...", flush=True)
                net = train_model(model, observe, s, data_cfg, tok.vocab_size)
                results[key] = f5_metrics(f5_probs(net, x, tok), p_bayes, x, world, tok)
                OUT.parent.mkdir(exist_ok=True)
                OUT.write_text(json.dumps(results, indent=1))
    return results


def values(results, model, cond, metric):
    return [results[k][metric] for k in results
            if k.startswith(f"{model} | {cond} |")]


def print_table(results):
    refs = results["referencias"]
    print("\nTest composicional F4 -> F5 (2.000 ejemplos de prueba). Media ± desv. típica [mín – máx]\n")
    print(f"{'':<28}{'P(relación)':>36}{'G45':>36}")
    for name, r in refs.items():
        print(f"{name:<28}{r['relation']:>36.3f}{r['g45']:>36.3f}")
    for model in MODELS:
        for cond in CONDITIONS:
            cells = []
            for metric in ("relation", "g45"):
                v = values(results, model, cond, metric)
                if not v:
                    cells.append("—")
                    continue
                sd = statistics.stdev(v) if len(v) > 1 else 0.0
                cells.append(f"{statistics.mean(v):.3f} ± {sd:.3f} [{min(v):.3f} – {max(v):.3f}]")
            print(f"{model + ', ' + cond:<28}{cells[0]:>36}{cells[1]:>36}")


def plot(results):
    refs = results["referencias"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric, title in ((axes[0], "relation", "P(relación)"), (axes[1], "g45", "G45")):
        groups = [(m, c) for m in MODELS for c in CONDITIONS]
        for i, (model, cond) in enumerate(groups):
            v = values(results, model, cond, metric)
            if not v:
                continue
            ax.scatter([i] * len(v), v, s=50, color=COLORS[model], alpha=0.85,
                       edgecolor="white", linewidth=1, zorder=3)
            ax.plot([i - 0.25, i + 0.25], [statistics.mean(v)] * 2, color=COLORS[model], lw=2.5)
        ax.axhline(refs["Bayes"][metric], color="#3a3a3a", lw=1.3, ls="--")
        ax.axhline(refs["Sin composición"][metric], color="#9a9a9a", lw=1.3, ls=":")
        ax.text(len(groups) - 0.5, refs["Bayes"][metric], " esquema (Bayes)", va="bottom", fontsize=9)
        ax.text(len(groups) - 0.5, refs["Sin composición"][metric], " sin composición",
                va="bottom", fontsize=9, color="#6a6a6a")
        ax.set_xticks(range(len(groups)), [f"{m}\n{c}" for m, c in groups], fontsize=9)
        ax.set_xlim(-0.6, len(groups) + 0.9)
        ax.set_title(title, fontsize=12, loc="left")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Test composicional F4 → F5: cada punto es una semilla; raya = media",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig("runs/composicional.png", dpi=150)
    print("\nFigura guardada en runs/composicional.png")


if __name__ == "__main__":
    results = json.loads(OUT.read_text()) if "--solo-figura" in sys.argv else run_all()
    print_table(results)
    plot(results)