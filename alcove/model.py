"""El modelo ALCOVE (Kruschke, 1992) adaptado a los registros del mundo de categorías.

    - cada nodo oculto es un registro guardado (un ejemplar);
    - activación oculta: a_j = exp(-c * sum_d alpha_d * [el valor d no coincide])
      (city-block con valores 0/1 y gradiente exponencial: r = q = 1);
    - salida: logits = phi * sum_j w_kj * a_j.

Diferencias con el artículo, para que la comparación con el GPT sea justa:
    - una tarea por campo objetivo (F1..F6, Y1, Y2), cada una con su atención y sus pesos;
    - misma causalidad que el GPT: para predecir un campo solo se usan los anteriores;
    - "?" no cuenta en la distancia (Kruschke: las dimensiones ausentes se colapsan).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from mundo.config import AlcoveConfig
from mundo.dataset import IGNORE, encode_example, sample_observed
from mundo.records import FEATURES, OUTCOMES, UNK, VALUES

# Las 10 "dimensiones" de un registro y la posición de su VALOR en la entrada x.
# x = <bos> CAT c F1 v F2 v F3 v F4 v F5 v F6 v ACT a Y1 v Y2 v   (21 tokens)
#     0     1   2 3  4 5  6 7  8 9  10 11 12 13 14 15 16 17 18 19 20
DIM_NAMES = ["CAT"] + FEATURES + ["ACT"] + OUTCOMES
VALUE_POS = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]

# Los 8 campos objetivo. El GPT predice el valor en la posición del NOMBRE del campo
# (la anterior al valor); ALCOVE pone su predicción en el mismo sitio.
TARGET_NAMES = FEATURES + OUTCOMES
TARGET_DIMS = [DIM_NAMES.index(name) for name in TARGET_NAMES]
PRED_POS = [VALUE_POS[d] - 1 for d in TARGET_DIMS]


def causal_mask():
    """allowed[t, d] = 1 si la dimensión d va ANTES del campo objetivo t."""
    allowed = torch.zeros(len(TARGET_NAMES), len(DIM_NAMES))
    for t, d in enumerate(TARGET_DIMS):
        allowed[t, :d] = 1.0
    return allowed


def build_memory(world, objects, tokenizer, data_cfg, per_object, rng, observe=sample_observed):
    """Los ejemplares: per_object registros de cada objeto, tal como se vivieron
    (con su encuentro y su máscara de observación). Devuelve un tensor (N, 21)."""
    xs = []
    for obj in objects:
        for _ in range(per_object):
            enc = world.sample_encounter(obj, rng=rng)
            x, _ = encode_example(tokenizer, obj, enc, observe(data_cfg, rng))
            xs.append(x)
    return torch.tensor(xs, dtype=torch.long)


class Alcove(nn.Module):
    def __init__(self, memory, tokenizer, cfg: AlcoveConfig):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = tokenizer.vocab_size
        self.unk = tokenizer.stoi[UNK]
        # Buffers: forman parte del modelo pero no se aprenden.
        self.register_buffer("h", memory[:, VALUE_POS])          # (N, D) valores de cada ejemplar
        self.register_buffer("value_ids", torch.tensor([tokenizer.stoi[v] for v in VALUES]))
        self.register_buffer("allowed", causal_mask())            # (T, D)
        n_targets, n_dims, n_nodes = len(TARGET_NAMES), len(DIM_NAMES), memory.shape[0]
        # Parámetros que se aprenden:
        # alpha[t, d]: atención de la tarea t a la dimensión d. Empieza igual en todas.
        self.alpha = nn.Parameter(torch.full((n_targets, n_dims), 1.0 / n_dims))
        # w[t, k, j]: asociación del ejemplar j con el valor k del campo t. Empieza en 0.
        self.w = nn.Parameter(torch.zeros(n_targets, len(VALUES), n_nodes))

    def hidden(self, idx):
        """Activaciones ocultas a_j para cada tarea: tensor (T, B, N)."""
        q = idx[:, VALUE_POS]                                       # (B, D)
        both_seen = (q != self.unk)[:, None, :] & (self.h != self.unk)[None, :, :]
        mismatch = ((q[:, None, :] != self.h[None, :, :]) & both_seen).float()   # (B, N, D)
        dist = torch.einsum("bnd,td->tbn", mismatch, self.alpha * self.allowed)
        return torch.exp(-self.cfg.specificity * dist)

    def forward(self, idx, targets=None):
        """Misma interfaz que el GPT: devuelve (logits, loss), logits de forma (B, 21, V)."""
        a_hid = self.hidden(idx)
        out = self.cfg.phi * torch.einsum("tbn,tkn->tbk", a_hid, self.w)   # (T, B, 2)
        B, L = idx.shape
        logits = torch.zeros(B, L, self.vocab_size, device=idx.device)
        for t, p in enumerate(PRED_POS):
            logits[:, p, :] = -1e4                  # solo pueden salir "0" o "1"
            logits[:, p, self.value_ids] = out[t]
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.view(-1),
                                   ignore_index=IGNORE)
        return logits, loss

    @torch.no_grad()
    def clamp_attention(self):
        """Kruschke: la atención no puede ser negativa."""
        self.alpha.clamp_(min=0.0)


if __name__ == "__main__":
    import random

    from mundo.config import DataConfig
    from mundo.dataset import split_objects
    from mundo.records import build_record_tokenizer
    from mundo.world import World

    data_cfg = DataConfig()
    world = World(seed=data_cfg.world_seed)
    tok = build_record_tokenizer(world.cfg)
    train_objs, _ = split_objects(world, data_cfg)

    # Una memoria diminuta: 1 registro de cada uno de los 4 primeros objetos.
    memory = build_memory(world, train_objs[:4], tok, data_cfg, 1, random.Random(1))
    model = Alcove(memory, tok, AlcoveConfig())

    print("Ejemplares guardados (nodos ocultos):")
    for j, row in enumerate(memory):
        print(f"  nodo {j}: " + " ".join(tok.decode(row.tolist())[1:]))

    query = memory[:1].clone()                     # la pista: el nodo 0...
    query[0, VALUE_POS[DIM_NAMES.index("F3")]] = tok.stoi[UNK]   # ...con F3 oculta
    print("\nPista:   " + " ".join(tok.decode(query[0].tolist())[1:]))

    t = TARGET_NAMES.index("Y1")
    a = model.hidden(query)[t, 0]
    print("\nActivación de cada nodo para predecir Y1 (atención inicial 0,1 en todo):")
    for j in range(len(memory)):
        print(f"  nodo {j}: {a[j].item():.3f}")
    print(f"\nUn desacuerdo multiplica la activación por exp(-c * 0,1) = "
          f"{torch.exp(torch.tensor(-model.cfg.specificity * 0.1)).item():.3f}")

    logits, _ = model(query)
    probs = torch.softmax(logits[0, PRED_POS[t], model.value_ids], dim=0)
    print(f"Con w = 0, P(Y1 = 1) = {probs[1].item():.3f}  (aún no ha aprendido nada)")