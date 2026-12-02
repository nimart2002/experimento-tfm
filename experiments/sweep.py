"""Barrido: ¿con qué profundidad, pasos y tasa de aprendizaje aprende el GPT el mundo de forma FIABLE?

    python -m experiments.sweep                 # entrena lo que falte (~1 h en CPU) y dibuja
    python -m experiments.sweep --solo-figura   # solo vuelve a dibujar desde runs/sweep.json

Es reanudable: guarda cada ejecución en runs/sweep.json en cuanto termina, y al volver a
lanzarlo se salta las que ya están. Puedes pararlo (Ctrl+C) y seguir otro día.
"""
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.gpt_vs_bayes import compare
from gpt.train import train
from mundo.config import DataConfig, GPTConfig, TrainConfig
from mundo.dataset import split_objects
from mundo.records import build_record_tokenizer
from mundo.world import World

# nombre -> (n_layer, pasos, lr máximo). El lr mínimo del coseno es siempre lr / 10.
CONFIGS = {
    "2 capas, 3.000, lr 3e-3":  (2, 3000, 3e-3),
    "4 capas, 3.000, lr 3e-3":  (4, 3000, 3e-3),
    "2 capas, 12.000, lr 3e-3": (2, 12000, 3e-3),
    "4 capas, 12.000, lr 3e-3": (4, 12000, 3e-3),
    "2 capas, 3.000, lr 1e-3":  (2, 3000, 1e-3),
    "4 capas, 3.000, lr 1e-3":  (4, 3000, 1e-3),
    "4 capas, 6.000, lr 1e-3":  (4, 6000, 1e-3),
}
SEEDS = [0, 1, 2]
FIELDS = ["F1", "F2", "F3", "F4", "F5", "F6", "Y1", "Y2", "TOTAL"]
XOR_FIELDS = ["F4", "F5", "Y1", "Y2"]      # los que exigen relaciones de tipo XOR
SOLVED = 0.01                              # KL por debajo de esto = "resuelto"
OUT = Path("runs/sweep.json")


def run_all():
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    data_cfg = DataConfig()
    world = World(seed=data_cfg.world_seed)
    tok = build_record_tokenizer(world.cfg)
    _, test_objs = split_objects(world, data_cfg)

    for name, (n_layer, steps, lr) in CONFIGS.items():
        for s in SEEDS:
            key = f"{name} | semilla {s}"
            if key in results:
                continue                                    # ya hecha: se salta
            print(f"Entrenando {key}...", flush=True)
            model, _ = train(
                data_cfg,
                model_cfg=GPTConfig(vocab_size=tok.vocab_size, n_layer=n_layer),
                train_cfg=TrainConfig(steps=steps, seed=s, lr=lr, min_lr=lr / 10,
                                      out_path=f"checkpoints/barrido_{n_layer}c_{steps}_lr{lr:g}_s{s}.pt"),
                verbose=False)
            stats = compare(model, world, tok, test_objs, data_cfg)
            results[key] = {f: stats[f]["kl"] / stats[f]["n"] for f in FIELDS}
            OUT.parent.mkdir(exist_ok=True)
            OUT.write_text(json.dumps(results, indent=1))     # guardar tras cada ejecución
    return results


def runs_of(results, name):
    return [results[f"{name} | semilla {s}"] for s in SEEDS if f"{name} | semilla {s}" in results]


def print_table(results):
    print(f"\nKL(Bayes || GPT) en objetos de prueba. Entre paréntesis: semillas con KL < {SOLVED}\n")
    header = f"{'configuración':<26}" + "".join(f"{f:>15}" for f in XOR_FIELDS + ["TOTAL"])
    print(header)
    print("-" * len(header))
    for name in CONFIGS:
        runs = runs_of(results, name)
        if not runs:
            continue
        cells = []
        for f in XOR_FIELDS + ["TOTAL"]:
            values = [r[f] for r in runs]
            solved = sum(v < SOLVED for v in values)
            cells.append(f"{statistics.mean(values):.4f} ({solved}/{len(values)})")
        print(f"{name:<26}" + "".join(f"{c:>15}" for c in cells))


def plot(results):
    panels = XOR_FIELDS + ["TOTAL"]
    names = [n for n in CONFIGS if runs_of(results, n)]
    alcove = None
    if Path("runs/seeds.json").exists():                  # referencia: ALCOVE (media de 5 semillas)
        alcove = json.loads(Path("runs/seeds.json").read_text())["ALCOVE"]
    fig, axes = plt.subplots(1, len(panels), figsize=(16, 4.6), sharey=True)
    for ax, f in zip(axes, panels):
        for i, name in enumerate(names):
            values = [r[f] for r in runs_of(results, name)]
            ax.scatter([i] * len(values), values, s=45, color="#f47230", alpha=0.85,
                       edgecolor="white", linewidth=1, zorder=3)
            ax.plot([i - 0.2, i + 0.2], [statistics.mean(values)] * 2, color="#f47230", lw=2.5)
        ax.axhline(SOLVED, color="#7a7a7a", lw=1.2, ls="--")
        if alcove:
            ax.axhline(statistics.mean(r[f] for r in alcove.values()), color="#257de0", lw=1.5,
                       ls=":", label="ALCOVE (media)")
        short = [n.replace(" capas", "c").replace(".000", "k").replace(", lr ", "\n").replace(", ", "·")
                 for n in names]                              # "2 capas, 3.000, lr 3e-3" -> "2c·3k\n3e-3"
        ax.set_xticks(range(len(names)), short, fontsize=8)
        ax.set_yscale("log")
        ax.set_title(f, fontsize=12)
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("KL(Bayes ‖ GPT) en prueba (log)")
    if alcove:
        axes[-1].legend(frameon=False, loc="upper right", fontsize=9)
    fig.suptitle(f"Barrido del GPT (capas · pasos / lr): cada punto es una semilla; raya = media; "
                 f"discontinua = umbral de 'resuelto' ({SOLVED})", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig("runs/sweep.png", dpi=150)
    print("\nFigura guardada en runs/sweep.png")


if __name__ == "__main__":
    results = json.loads(OUT.read_text()) if "--solo-figura" in sys.argv else run_all()
    print_table(results)
    plot(results)