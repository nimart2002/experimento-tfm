"""Paso 5: ALCOVE frente al observador bayesiano, campo a campo.

    python -m experiments.compare_bayes
"""
import math
import random

import torch

from mundo.bayes import target_probs
from mundo.config import AlcoveConfig, DataConfig
from mundo.dataset import IGNORE, get_batch, split_objects
from alcove.model import PRED_POS, TARGET_NAMES
from mundo.records import build_record_tokenizer
from alcove.train import train_alcove
from mundo.world import World

EPS = 1e-6      # para no calcular nunca log(0)


def compare(model, world, tok, x, y, chunk=250):
    """Para cada campo: pérdida de ALCOVE, pérdida de Bayes y KL(Bayes || ALCOVE) medias."""
    one, zero = tok.stoi["1"], tok.stoi["0"]
    with torch.no_grad():
        logits = torch.cat([model(x[i:i + chunk])[0] for i in range(0, len(x), chunk)])
    stats = {name: {"alcove": [], "bayes": [], "kl": []} for name in TARGET_NAMES}
    for b in range(len(x)):
        p_bayes = target_probs(tok.decode(x[b].tolist()), world)
        for name, p in zip(TARGET_NAMES, PRED_POS):
            if y[b, p] == IGNORE:
                continue                                  # valor oculto: no se evalúa
            pa = torch.softmax(logits[b, p, [zero, one]], dim=0)[1].item()
            pa = min(max(pa, EPS), 1 - EPS)
            pb = min(max(p_bayes[p], EPS), 1 - EPS)
            target = 1 if y[b, p].item() == one else 0
            stats[name]["alcove"].append(-math.log(pa if target else 1 - pa))
            stats[name]["bayes"].append(-math.log(pb if target else 1 - pb))
            stats[name]["kl"].append(pb * math.log(pb / pa) + (1 - pb) * math.log((1 - pb) / (1 - pa)))
    out = {name: {k: sum(v) / len(v) for k, v in s.items()} for name, s in stats.items()}
    for name, s in stats.items():
        out[name]["n"] = len(s["kl"])           # nº de ejemplos evaluados en ese campo
    return out

def print_table(title, results):
    print(f"\n{title}")
    print(f"  {'campo':>5}  {'ALCOVE':>7}  {'Bayes':>7}  {'exceso':>7}  {'KL':>7}")
    for name, r in results.items():
        print(f"  {name:>5}  {r['alcove']:7.3f}  {r['bayes']:7.3f}  "
              f"{r['alcove'] - r['bayes']:+7.3f}  {r['kl']:7.4f}")


if __name__ == "__main__":
    data_cfg, cfg = DataConfig(), AlcoveConfig()
    model, _ = train_alcove(data_cfg, cfg, verbose=False)

    world = World(seed=data_cfg.world_seed)
    tok = build_record_tokenizer(world.cfg)
    train_objs, test_objs = split_objects(world, data_cfg)
    rng = random.Random(20_000)                          # conjunto nuevo, distinto del de train
    x_tr, y_tr = get_batch(world, train_objs, tok, data_cfg, 2000, rng)
    x_te, y_te = get_batch(world, test_objs, tok, data_cfg, 2000, rng)

    print_table("Objetos de ENTRENAMIENTO", compare(model, world, tok, x_tr, y_tr))
    print_table("Objetos de PRUEBA (nunca vistos)", compare(model, world, tok, x_te, y_te))