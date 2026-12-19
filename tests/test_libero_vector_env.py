import numpy as np

from experiments.libero import libero_vector_env


class _FakeEnv:
    def __init__(self):
        self.closed = False
        self.reset_count = 0

    def reset(self, **kwargs):
        self.reset_count += 1
        return {"reset": self.reset_count, **kwargs}

    def set_init_state(self, state):
        return {"state": state}

    def step(self, action):
        return {"action": action}, 1.0, True, {"source": "serial"}

    def close(self):
        self.closed = True


def test_darwin_single_env_uses_serial_adapter(monkeypatch):
    monkeypatch.setattr(libero_vector_env.sys, "platform", "darwin")
    created = []

    def make_env():
        env = _FakeEnv()
        created.append(env)
        return env

    vec = libero_vector_env.LiberoAsyncVectorEnv([make_env])
    assert len(created) == 1
    assert vec.is_serial
    assert vec.processes == []
    assert vec.reset(seed=7) == [{"reset": 1, "seed": 7}]
    assert vec.set_init_state_each([[1, 2]]) == [{"state": [1, 2]}]

    obs, rewards, dones, infos = vec.step_selective([True], [[0.5]])
    assert obs == [{"action": [0.5]}]
    np.testing.assert_array_equal(rewards, [1.0])
    np.testing.assert_array_equal(dones, [True])
    assert infos == [{"source": "serial", "_done": True}]

    obs, rewards, dones, infos = vec.step_selective([False], [[0.0]])
    assert obs == [None]
    np.testing.assert_array_equal(rewards, [0.0])
    np.testing.assert_array_equal(dones, [False])
    assert infos == [{}]

    vec.close()
    assert created[0].closed
