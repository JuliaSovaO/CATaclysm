"""Рівні, узгоджені з роботом (R*, N*): двійковий ІЧ і випадкова яскравість."""
import numpy as np

from cataclysm.env import SwarmEnv, load_env_config


def _run(level, episodes=3):
    env = SwarmEnv(load_env_config(level))
    rng = np.random.default_rng(0)
    ir, mate, ks = set(), set(), set()
    for ep in range(episodes):
        env.reset(seed=ep)
        ks.add(round(env._k_scale, 6))
        while env.agents:
            obs, *_ = env.step({a: int(rng.integers(4)) for a in env.agents})
            for v in obs.values():
                ir.add(round(float(v[0]), 6))
                mate.add(float(v[3]))
    return ir, mate, ks


def test_binary_ir_gives_only_zero_or_one():
    ir, _, _ = _run("R2")
    assert ir <= {0.0, 1.0}
    assert ir == {0.0, 1.0}


def test_continuous_ir_is_unchanged_on_c_levels():
    ir, _, ks = _run("C2")
    assert len(ir) > 5
    assert ks == {1.0}


def test_brightness_is_random_within_range():
    _, _, ks = _run("R1", episodes=8)
    assert len(ks) > 3
    assert min(ks) >= 0.7 and max(ks) <= 1.3


def test_fixed_brightness_levels():
    assert _run("R2_dim")[2] == {0.7}
    assert _run("R2_bright")[2] == {1.3}


def test_no_mate_levels_never_see_the_mate():
    for lvl in ("N0", "N1", "N2"):
        _, mate, _ = _run(lvl, episodes=4)
        assert mate == {0.0}
