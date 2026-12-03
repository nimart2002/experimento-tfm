"""Controles del test composicional.

Control 1 — mismo número de registros, cambia CUÁLES ve el modelo:
    F4 y F5 se observan juntos solo en dos categorías (una con u ⊕ v = 0 y otra con u ⊕ v = 1).
    En las otras dos nunca aparecen juntos. Se prueba en esas dos.
    Si el modelo transfiere, la relación F4-F5 se ha abstraído por encima de la categoría.

Control 2 — dar el verdadero z:
    Se añade el token "Z" justo después de la categoría:
        <bos> CAT MIP Z 1 F1 0 F2 ? ... END        (24 tokens; "Z ?" si se oculta)
    Z no es objetivo de la pérdida: las predicciones que se entrenan son las mismas.

El mundo no cambia (la huella sigue igual): solo cambia el formato de los registros.
"""
import torch

from mundo.compositional import observe_compositional, observe_test
from mundo.dataset import IGNORE, sample_observed
from mundo.records import BOS, UNK, build_vocab, format_record, target_mask
from mundo.tokenizer import Tokenizer

Z = "Z"


def build_control_tokenizer(cfg=None):
    """El vocabulario de siempre más el token "Z"."""
    return Tokenizer(build_vocab(cfg) + [Z])


def format_control(obj, enc, observed, show_z=None):
    """Lista de tokens con <bos> delante.

    show_z: None  -> sin token Z (formato original)
            True  -> "Z 0" o "Z 1"
            False -> "Z ?"
    """
    tokens = [BOS] + format_record(obj, enc, observed)
    if show_z is not None:
        tokens[3:3] = [Z, str(obj.z) if show_z else UNK]     # justo después de CAT <nombre>
    return tokens


def encode_control(tok, obj, enc, observed, show_z=None):
    tokens = format_control(obj, enc, observed, show_z)
    ids, mask = tok.encode(tokens), target_mask(tokens)
    return ids[:-1], [i if m else IGNORE for i, m in zip(ids[1:], mask[1:])]


# Funciones de observación: reciben también el objeto (el control 1 depende de su categoría)
def observe_standard(cfg, rng, obj):
    return sample_observed(cfg, rng)


def observe_never_together(cfg, rng, obj):
    return observe_compositional(cfg, rng)


def observe_for_test(cfg, rng, obj):
    return observe_test(cfg, rng)


def make_observe_by_category(together):
    """F4 y F5 pueden verse juntos solo en las categorías de `together`."""
    def observe(cfg, rng, obj):
        if obj.category in together:
            return sample_observed(cfg, rng)
        return observe_compositional(cfg, rng)
    return observe


def split_categories(world):
    """Elige una categoría con u ⊕ v = 0 y otra con u ⊕ v = 1 para ver F4 y F5 juntos."""
    together = []
    for parity in (0, 1):
        together.append(next(c for c in world.cfg.category_names
                             if (world.uv_of[c][0] ^ world.uv_of[c][1]) == parity))
    held_out = [c for c in world.cfg.category_names if c not in together]
    return together, held_out


def get_batch_control(world, objects, tok, cfg, batch_size, rng, observe, p_show_z=None):
    """Un lote. p_show_z: None = sin token Z; si no, probabilidad de ver "Z <valor>"."""
    xs, ys = [], []
    for _ in range(batch_size):
        obj = rng.choice(objects)
        enc = world.sample_encounter(obj, rng=rng)
        observed = observe(cfg, rng, obj)
        show_z = None if p_show_z is None else rng.random() < p_show_z
        x, y = encode_control(tok, obj, enc, observed, show_z)
        xs.append(x)
        ys.append(y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def bayes_f5_given_z(category, z, world):
    """P(F5 = 1 | c, z): con z conocido, F4 ya no aporta nada. F5 = v ⊕ z ⊕ n5."""
    eta5 = world.cfg.eta[4]
    _, v = world.uv_of[category]
    return 1 - eta5 if (v ^ z) == 1 else eta5