"""El mundo no debe cambiar sin que nos enteremos: su huella está fijada aquí."""
from tools.huella import fingerprint

# Huella de world_seed=0 con la configuración por defecto (la misma que dieron
# GPT-2-Categorizaci-n y alcove-categorias antes de unificarlos).
EXPECTED = "1eb45d0e07d82d34"


def test_names_of_seed_0():
    assert fingerprint("mundo")["nombres"] == [
        ((0, 0), "RUD"), ((0, 1), "KAV"), ((1, 0), "MIP"), ((1, 1), "ZET")]


def test_world_has_not_changed():
    assert fingerprint("mundo")["HUELLA"] == EXPECTED