"""Test composicional F4 -> F5 (guía, Apéndice F.3).

Idea: el modelo aprende las relaciones F3-F4 y F3-F5 por SEPARADO (en entrenamiento, F4 y F5
nunca se observan en el mismo registro) y en la prueba se le pide su COMBINACIÓN:
predecir F5 a partir de F4, con F3 oculto.

    F4 = u ⊕ z ⊕ n4,   F5 = v ⊕ z ⊕ n5   =>   F5 = F4 ⊕ u ⊕ v ⊕ n4 ⊕ n5
    P(F5 = F4 ⊕ u ⊕ v | c, F4) = (1 - eta)^2 + eta^2 = 0.82

No se quita ningún objeto ni ningún perfil: el mundo es el mismo (no hay sesgo de selección,
F.4). Solo cambia QUÉ se observa a la vez.
"""
import math

import torch

from mundo.dataset import encode_example, sample_observed

F3, F4, F5 = 2, 3, 4          # índices de F3, F4, F5 en la máscara de observación


def observe_compositional(cfg, rng):
    """Máscara de entrenamiento: la estándar, pero si F4 y F5 salen visibles, se oculta una."""
    observed = list(sample_observed(cfg, rng))
    if observed[F4] and observed[F5]:
        observed[F4 if rng.random() < 0.5 else F5] = False
    return tuple(observed)


def observe_test(cfg, rng):
    """Máscara de prueba: F3 oculto, F4 y F5 visibles; el resto, como siempre."""
    observed = list(sample_observed(cfg, rng))
    observed[F3], observed[F4], observed[F5] = False, True, True
    return tuple(observed)


def get_batch_with(world, objects, tokenizer, cfg, batch_size, rng, observe):
    """Como dataset.get_batch, pero con la función de observación que se le pase."""
    xs, ys = [], []
    for _ in range(batch_size):
        obj = rng.choice(objects)
        enc = world.sample_encounter(obj, rng=rng)
        observed = observe(cfg, rng)
        show_category = rng.random() >= cfg.p_hide_category
        x, y = encode_example(tokenizer, obj, enc, observed, show_category)
        xs.append(x)
        ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def f5_metrics(p_model, p_bayes, x, world, tok):
    """Métricas del test composicional sobre un lote de prueba.

    p_model, p_bayes: listas con P(F5 = 1) de cada ejemplo según el modelo y según Bayes.
    Devuelve:
        kl:       KL(Bayes || modelo) media en F5
        relation: P(F5 = F4 ⊕ u ⊕ v) media   (0,82 = óptimo; 0,50 = no usa F4)
        g45:      1/4 sum_c (-1)^(u⊕v) [q(F5=1 | c, F4=1) - q(F5=1 | c, F4=0)]   (exacto: 0,64)
    """
    kl, relation, groups = [], [], {}
    for b in range(len(x)):
        tokens = tok.decode(x[b].tolist())
        category, f4 = tokens[2], int(tokens[tokens.index("F4") + 1])
        u, v = world.uv_of[category]
        pm = min(max(p_model[b], 1e-6), 1 - 1e-6)
        pb = p_bayes[b]
        kl.append(pb * math.log(pb / pm) + (1 - pb) * math.log((1 - pb) / (1 - pm)))
        relation.append(pm if (f4 ^ u ^ v) == 1 else 1 - pm)
        groups.setdefault((category, f4), []).append(pm)
    g45 = 0.0
    for category in world.cfg.category_names:
        u, v = world.uv_of[category]
        diff = (sum(groups[(category, 1)]) / len(groups[(category, 1)])
                - sum(groups[(category, 0)]) / len(groups[(category, 0)]))
        g45 += (-1) ** (u ^ v) * diff / 4
    return {"kl": sum(kl) / len(kl), "relation": sum(relation) / len(relation), "g45": g45}