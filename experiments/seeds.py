"""GPT y ALCOVE con varias semillas: ¿qué resultados son estables?

    python -m experiments.seeds                 # entrena 5 GPT y 5 ALCOVE (~10 min) y dibuja
    python -m experiments.seeds --solo-figura   # solo vuelve a dibujar desde runs/seeds.json

Mismo mundo (world_seed = 0) en todas las ejecuciones; lo que cambia es la semilla del
entrenamiento: la inicialización del GPT, el orden de los lotes y, en ALCOVE, la memoria.
Todos se evalúan en los MISMOS 2.000 ejemplos de objetos de prueba (semilla 777).
"""
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from alcove.train import train_alcove
from experiments.gpt_vs_bayes import compare
from gpt.train import train
from mundo.config import AlcoveConfig, DataConfig, TrainConfig
from mundo.dataset import split_objects
from mundo.records import build_record_tokenizer
from mundo.world import World

SEEDS = [0, 1, 2, 3, 4]
FIELDS = ["F1", "F2", "F3", "F4", "F5", "F6", "Y1", "Y2", "TOTAL"]
OUT = Path("runs/seeds.json")
COLORS = {"GPT": "#f47230", "ALCOVE": "#257de0"}


def kl_by_field(stats):
    return {f: stats[f]["kl"] / stats[f]["n"] for f in FIELDS}


def run_all():
    data_cfg = DataConfig()
    world = World(seed=data_cfg.world_seed)
    tok = build_record_tokenizer(world.cfg)
    _, test_objs = split_objects(world, data_cfg)

    results = {"GPT": {}, "ALCOVE": {}}
    for s in SEEDS:
        print(f"Semilla {s}: GPT...", flush=True)
        gpt, _ = train(data_cfg, train_cfg=TrainConfig(seed=s, out_path=f"checkpoints/gpt_semilla{s}.pt"),
                       verbose=False)
        results["GPT"][s] = kl_by_field(compare(gpt, world, tok, test_objs, data_cfg))
        print(f"Semilla {s}: ALCOVE...", flush=True)
        alcove, _ = train_alcove(data_cfg, AlcoveConfig(seed=s, memory_seed=s + 1), verbose=False)
        results["ALCOVE"][s] = kl_by_field(compare(alcove, world, tok, test_objs, data_cfg))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1))
    return results


def summarize(values):
    """Media, desviación típica, mínimo y máximo de una lista de números."""
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return statistics.mean(values), sd, min(values), max(values)


def print_table(results):
    print("\nKL(Bayes || modelo) en objetos de prueba, 5 semillas: media ± desv. típica [mín – máx]\n")
    print(f"{'campo':>6} | {'GPT':^30} | {'ALCOVE':^30}")
    print("-" * 72)
    for f in FIELDS:
        cells = []
        for model in ("GPT", "ALCOVE"):
            m, sd, lo, hi = summarize([results[model][s][f] for s in results[model]])
            cells.append(f"{m:.4f} ± {sd:.4f} [{lo:.4f} – {hi:.4f}]")
        print(f"{f:>6} | {cells[0]:^30} | {cells[1]:^30}")


def plot(results):
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, f in enumerate(FIELDS):
        for k, model in enumerate(("GPT", "ALCOVE")):
            values = [results[model][s][f] for s in results[model]]
            y = i + (k - 0.5) * 0.25                      # GPT un poco arriba, ALCOVE un poco abajo
            ax.scatter(values, [y] * len(values), s=40, color=COLORS[model], alpha=0.8,
                       edgecolor="white", linewidth=1, zorder=3,
                       label=model if i == 0 else None)
            ax.plot([statistics.mean(values)] * 2, [y - 0.15, y + 0.15], color=COLORS[model], lw=2.5)
    ax.set_yticks(range(len(FIELDS)), FIELDS)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("KL(Bayes ‖ modelo) en objetos de prueba (escala log); raya = media")
    ax.set_title("GPT y ALCOVE con 5 semillas: cada punto es una ejecución", fontsize=11, loc="left")
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig("runs/seeds.png", dpi=150)
    print("\nFigura guardada en runs/seeds.png")


if __name__ == "__main__":
    if "--solo-figura" in sys.argv:
        results = json.loads(OUT.read_text())
    else:
        results = run_all()
    print_table(results)
    plot(results)