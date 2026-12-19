from __future__ import annotations

import sys
import types

import numpy as np
import pytest
import torch

from experiments.libero import libero_eval_utils


class FakeTask:
    problem_folder = "goal_task"
    init_states_file = "task0.pruned_init"


class FakeSuite:
    def get_task(self, task_id):
        assert task_id == 0
        return FakeTask()


def _patch_libero(monkeypatch, init_root):
    package = types.ModuleType("libero")
    submodule = types.ModuleType("libero.libero")
    submodule.get_libero_path = lambda key: str(init_root) if key == "init_states" else None
    package.libero = submodule
    monkeypatch.setitem(sys.modules, "libero", package)
    monkeypatch.setitem(sys.modules, "libero.libero", submodule)
    monkeypatch.setattr(libero_eval_utils, "ensure_libero_config", lambda: None)


def test_load_libero_init_states_allows_trusted_numpy_payload(monkeypatch, tmp_path):
    init_root = tmp_path / "init_files"
    task_dir = init_root / "goal_task"
    task_dir.mkdir(parents=True)
    expected = [np.arange(5, dtype=np.float32)]
    torch.save(expected, task_dir / "task0.pruned_init")
    _patch_libero(monkeypatch, init_root)

    actual = libero_eval_utils.load_libero_init_states(FakeSuite(), 0)

    assert len(actual) == 1
    assert np.array_equal(actual[0], expected[0])


def test_load_libero_init_states_rejects_path_escape(monkeypatch, tmp_path):
    init_root = tmp_path / "init_files"
    init_root.mkdir()
    outside = tmp_path / "task0.pruned_init"
    torch.save([np.zeros(1)], outside)
    _patch_libero(monkeypatch, init_root)

    class EscapingTask(FakeTask):
        problem_folder = ".."

    class EscapingSuite(FakeSuite):
        def get_task(self, task_id):
            return EscapingTask()

    with pytest.raises(ValueError, match="outside"):
        libero_eval_utils.load_libero_init_states(EscapingSuite(), 0)
