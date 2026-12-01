"""Huella del mundo y de los datos.

Si el mundo cambia (aunque sea un valor), la huella cambia. tests/test_huella.py la fija.
Uso, desde la raíz del repositorio:
    python tools/huella.py
"""
import hashlib
import importlib
import os
import random
import sys

# Al ejecutar un script, Python busca módulos en la carpeta del script, no en la actual.
# Añadimos la carpeta actual para poder importar el paquete del repositorio en el que estamos.
sys.path.insert(0, os.getcwd())


def sha(obj):
    """Resumen corto (16 caracteres hexadecimales) de cualquier objeto de Python."""
    return hashlib.sha256(repr(obj).encode()).hexdigest()[:16]


def fingerprint(pkg):
    config = importlib.import_module(f"{pkg}.config")
    world_mod = importlib.import_module(f"{pkg}.world")
    records = importlib.import_module(f"{pkg}.records")
    dataset = importlib.import_module(f"{pkg}.dataset")

    cfg = config.DataConfig()
    world = world_mod.World(seed=cfg.world_seed)
    tok = records.build_record_tokenizer(world.cfg)
    train, test = dataset.split_objects(world, cfg)
    x, y = dataset.get_batch(world, train, tok, cfg, batch_size=256, rng=random.Random(0))

    parts = {
        "nombres": sorted(world.name_of.items()),
        "vocabulario": sha(tok.vocab),
        "objetos": sha([(o.object_id, o.category, o.u, o.v, o.z, o.n, o.x) for o in train + test]),
        "lote": sha((x.tolist(), y.tolist())),
    }
    parts["HUELLA"] = sha(parts)
    return parts


if __name__ == "__main__":
    pkg = sys.argv[1] if len(sys.argv) > 1 else "mundo"
    for name, value in fingerprint(pkg).items():
        print(f"{name:<12} {value}")