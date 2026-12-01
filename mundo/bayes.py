"""Observador bayesiano exacto: la mejor predicción posible de cada campo.

Conoce las ecuaciones del mundo. Para cada campo objetivo:
    1. enumera las 8 hipótesis h = (u, v, z);
    2. las pondera por su probabilidad a priori y por la verosimilitud de lo observado ANTES
       de ese campo (dado h, las propiedades son independientes: la verosimilitud es un producto);
    3. predice promediando sobre el posterior.

Usa la misma causalidad que el GPT y ALCOVE: solo lo que va antes en el registro.
"""
import math

from mundo.dataset import IGNORE
from mundo.records import FEATURES, TARGET_FIELDS, UNK

HYPOTHESES = [(u, v, z) for u in (0, 1) for v in (0, 1) for z in (0, 1)]


def bern(value, p1):
    """Probabilidad de 'value' (0 o 1) para una variable que vale 1 con probabilidad p1."""
    return p1 if value == 1 else 1.0 - p1


def p_feature_1(i, h, cfg):
    """P(F_{i+1} = 1 | h). i = 0..5."""
    u, v, z = h
    if i == 5:
        return cfg.p_x6                               # F6 es irrelevante
    book = (u, v, z, u ^ z, v ^ z)[i]                 # valor "de libro"
    eta = cfg.eta[i]
    return 1.0 - eta if book == 1 else eta            # se desvía con probabilidad eta


def p_y1_1(h, a, cfg):
    u, v, z = h
    book = u ^ z ^ a
    return 1.0 - cfg.epsilon[0] if book == 1 else cfg.epsilon[0]


def p_y2_1(h, y1, cfg):
    u, v, z = h
    book = v ^ y1
    return 1.0 - cfg.epsilon[1] if book == 1 else cfg.epsilon[1]


def prior(h, cfg):
    u, v, z = h
    return 0.25 * bern(z, cfg.p_z)                    # p(u, v) = 1/4


def likelihood(h, ev, world):
    """Verosimilitud de la evidencia ev dada la hipótesis h."""
    cfg = world.cfg
    if ev.get("CAT") is not None and world.uv_of[ev["CAT"]] != h[:2]:
        return 0.0                                    # la etiqueta fija (u, v)
    lik = 1.0
    for i, name in enumerate(FEATURES):
        if name in ev:
            lik *= bern(ev[name], p_feature_1(i, h, cfg))
    if "Y1" in ev and "ACT" in ev:
        lik *= bern(ev["Y1"], p_y1_1(h, ev["ACT"], cfg))
    if "Y2" in ev and "Y1" in ev:
        lik *= bern(ev["Y2"], p_y2_1(h, ev["Y1"], cfg))
    return lik


def posterior(ev, world):
    weights = [prior(h, world.cfg) * likelihood(h, ev, world) for h in HYPOTHESES]
    total = sum(weights)
    return [w / total for w in weights]


def predict(field, ev, world):
    """P(field = 1 | evidencia anterior ev)."""
    cfg = world.cfg
    post = posterior(ev, world)
    p = 0.0
    for w, h in zip(post, HYPOTHESES):
        if field in FEATURES:
            q = p_feature_1(FEATURES.index(field), h, cfg)
        elif field == "Y1":
            q = p_y1_1(h, ev["ACT"], cfg)
        elif field == "Y2":
            if "Y1" in ev:
                q = p_y2_1(h, ev["Y1"], cfg)
            else:                                     # Y1 oculto: se promedia sobre Y1
                p1 = p_y1_1(h, ev["ACT"], cfg)
                q = p1 * p_y2_1(h, 1, cfg) + (1 - p1) * p_y2_1(h, 0, cfg)
        else:
            raise ValueError(field)
        p += w * q
    return p


def target_probs(tokens, world):
    """Para una secuencia de tokens (<bos> + registro), devuelve {posición: P(valor = 1)}.

    La posición es la del NOMBRE del campo, igual que en el GPT y en ALCOVE:
    ahí es donde se predice el valor que viene a continuación.
    """
    ev, probs = {}, {}
    for t in range(len(tokens) - 1):
        name, value = tokens[t], tokens[t + 1]
        if name in TARGET_FIELDS:
            probs[t] = predict(name, ev, world)
        if name in ("CAT",) and value != UNK:
            ev["CAT"] = value
        elif (name in TARGET_FIELDS or name == "ACT") and value != UNK:
            ev[name] = int(value)
    return probs

def field_losses(world, tok, x, y):
    """Pérdida media de Bayes por campo en un lote (x, y): el mínimo alcanzable."""
    sums = {}
    for b in range(len(x)):
        tokens = tok.decode(x[b].tolist())
        for pos, p1 in target_probs(tokens, world).items():
            target = y[b, pos].item()
            if target == IGNORE:
                continue
            p = p1 if tok.itos[target] == "1" else 1.0 - p1
            s = sums.setdefault(tokens[pos], [0.0, 0])
            s[0] -= math.log(p)
            s[1] += 1
    return {name: total / n for name, (total, n) in sums.items()}

if __name__ == "__main__":
    from mundo.world import World

    world = World(seed=0)
    name_u0 = world.name_of[(0, 0)]                   # una categoría con u = 0
    print(f"Categoría {name_u0}: (u, v) = (0, 0)")
    print(f"  P(F4 = 1 | {name_u0})              = {predict('F4', {'CAT': name_u0}, world):.3f}")
    print(f"  P(F4 = 1 | {name_u0}, F3 = 1)      = {predict('F4', {'CAT': name_u0, 'F3': 1}, world):.3f}")
    print(f"  P(F4 = 1 | {name_u0}, F3 = 0)      = {predict('F4', {'CAT': name_u0, 'F3': 0}, world):.3f}")
    ev = {"CAT": name_u0, "F3": 1, "F4": 1, "F5": 1, "ACT": 0}
    print(f"  P(Y1 = 1 | {name_u0}, F3=F4=F5=1, a=0) = {predict('Y1', ev, world):.3f}")