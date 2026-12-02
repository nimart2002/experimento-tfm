"""El GPT puede entrenarse con otra máscara de observación (test composicional)."""
from gpt.train import train
from mundo.compositional import observe_compositional
from mundo.config import DataConfig, TrainConfig


def test_gpt_trains_with_compositional_mask(tmp_path):
    cfg = TrainConfig(steps=5, eval_every=5, n_eval=50, out_path=str(tmp_path / "m.pt"))
    model, history = train(DataConfig(n_train_objects=50, n_test_objects=20), train_cfg=cfg,
                           verbose=False, observe=observe_compositional)
    assert [h["step"] for h in history] == [0, 5]