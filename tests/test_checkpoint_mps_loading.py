from __future__ import annotations

import pytest
import torch

from g05.utils.checkpoint.checkpoint_utils import load_model_from_checkpoint


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 2)


def test_meta_checkpoint_load_casts_before_materializing(monkeypatch, tmp_path):
    checkpoint_path = tmp_path / "model.pt"
    expected = TinyModel().state_dict()
    torch.save({"model_state_dict": expected}, checkpoint_path)

    monkeypatch.setattr("hydra.utils.instantiate", lambda _cfg: TinyModel())
    model = load_model_from_checkpoint(
        {},
        str(checkpoint_path),
        device="cpu",
        use_meta_device=True,
        param_dtype=torch.float16,
    )

    assert all(not parameter.is_meta for parameter in model.parameters())
    assert {parameter.dtype for parameter in model.parameters()} == {torch.float16}
    torch.testing.assert_close(
        model.linear.weight.float(), expected["linear.weight"], rtol=1e-3, atol=1e-3
    )
    torch.testing.assert_close(
        model.linear.bias.float(), expected["linear.bias"], rtol=1e-3, atol=1e-3
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")
def test_meta_checkpoint_materializes_on_real_mps(monkeypatch, tmp_path):
    checkpoint_path = tmp_path / "model.pt"
    torch.save({"model_state_dict": TinyModel().state_dict()}, checkpoint_path)
    monkeypatch.setattr("hydra.utils.instantiate", lambda _cfg: TinyModel())

    model = load_model_from_checkpoint(
        {},
        str(checkpoint_path),
        device="mps",
        use_meta_device=True,
        param_dtype=torch.float16,
    )

    assert {parameter.device.type for parameter in model.parameters()} == {"mps"}
    assert {parameter.dtype for parameter in model.parameters()} == {torch.float16}
    torch.mps.synchronize()
