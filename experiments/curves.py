"""Paso 6: curvas de aprendizaje por campo y ablaciones de ALCOVE.

    python -m experiments.curves                # entrena las tres variantes, guarda y dibuja
    python -m experiments.curves --solo-figura  # solo vuelve a dibujar desde runs/
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # dibuja en archivo, sin abrir ventanas
import matplotlib.pyplot as plt

from mundo.bayes import field_losses
from mundo.config import AlcoveConfig, DataConfig
from mundo.dataset import split_objects
from alcove.model import TARGET_NAMES
from mundo.records import build_record_tokenizer
from alcove.train import make_eval_sets, train_alcove
from mundo.world import World

RUNS = Path("runs")

# Variantes: nombre -> (etiqueta para la figura, configuración, color)
VARIANTS = {
    "base":         ("ALCOVE",                 AlcoveConfig(),                     "#257de0"),
    "sin_atencion": ("sin aprender atención",  AlcoveConfig(lr_alpha=0.0),         "#f47230"),
    "memoria_1":    ("1 registro por objeto",  AlcoveConfig(records_per_object=1), "#00b894"),
}


def run_all(data_cfg):
    RUNS.mkdir(exist_ok=True)
    for name, (label, cfg, _) in VARIANTS.items():
        print(f"Entrenando: {label}...")
        _, history = train_alcove(data_cfg, cfg, verbose=False)
        out = {"config": asdict(cfg), "history": history}
        (RUNS / f"curvas_{name}.json").write_text(json.dumps(out, indent=1))

    # Referencia: la pérdida de Bayes en el MISMO conjunto de prueba que usa train_alcove.
    world = World(seed=data_cfg.world_seed)
    tok = build_record_tokenizer(world.cfg)
    train_objs, test_objs = split_objects(world, data_cfg)
    _, (x_te, y_te) = make_eval_sets(world, train_objs, test_objs, tok, data_cfg, AlcoveConfig())
    (RUNS / "bayes_prueba.json").write_text(json.dumps(field_losses(world, tok, x_te, y_te), indent=1))


def plot():
    bayes = json.loads((RUNS / "bayes_prueba.json").read_text())
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharex=True)
    for ax, field in zip(axes.flat, TARGET_NAMES):
        for name, (label, _, color) in VARIANTS.items():
            history = json.loads((RUNS / f"curvas_{name}.json").read_text())["history"]
            steps = [h["step"] for h in history]
            ax.plot(steps, [h["fields"][field] for h in history], color=color, lw=2, label=label)
        ax.axhline(bayes[field], color="#7a7a7a", lw=1.5, ls="--", label="Bayes (óptimo)")
        ax.set_title(field, fontsize=12)
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        top = max(0.75, bayes[field] + 0.12)
        ax.set_ylim(bayes[field] - 0.05, top)
    for ax in axes[1]:
        ax.set_xlabel("paso")
    for ax in axes[:, 0]:
        ax.set_ylabel("pérdida en prueba (nats)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RUNS / "curvas.png", dpi=150)
    print(f"Figura guardada en {RUNS / 'curvas.png'}")


if __name__ == "__main__":
    if "--solo-figura" not in sys.argv:
        run_all(DataConfig())
    plot()