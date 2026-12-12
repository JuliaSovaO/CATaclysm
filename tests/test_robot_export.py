"""Експорт політики на Codey Rocky: ваги в одному файлі, інференс на чистому Python, заглушки заліза."""
import argparse
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch

from cataclysm.env import SwarmEnv, load_env_config
from cataclysm.train.common import ActorCritic, save_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_robot_policy", ROOT / "scripts" / "build_robot_policy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _install_stubs(light=30, obstacle=False, received="B"):
    log = {"drive": [], "ir_sent": [], "display": []}
    codey = types.ModuleType("codey")
    codey.light_sensor = _Obj(get_value=lambda: light)
    codey.ir = _Obj(send=lambda m: log["ir_sent"].append(m), receive=lambda: received)
    codey.display = _Obj(show=lambda v: log["display"].append(v))
    codey.button_a = _Obj(is_pressed=lambda: False)
    codey.button_b = _Obj(is_pressed=lambda: False)
    rocky = types.ModuleType("rocky")
    rocky.drive = lambda l, r: log["drive"].append((l, r))
    rocky.stop = lambda: log["drive"].append("stop")
    rocky.color_ir_sensor = _Obj(is_obstacle_ahead=lambda: obstacle)
    event = types.ModuleType("event")
    for name in ("start", "button_a_pressed", "button_b_pressed", "button_c_pressed"):
        setattr(event, name, lambda f: f)
    for name, m in (("codey", codey), ("rocky", rocky), ("event", event)):
        sys.modules[name] = m
    return log


def _build_module(tmp_path, seed=0, **over):
    torch.manual_seed(seed)
    net = ActorCritic(32)
    for p in net.actor.parameters():
        torch.nn.init.normal_(p, std=0.3)
    ck = tmp_path / "net.pt"
    save_checkpoint(ck, net, 4)
    b = _load_builder()
    args = argparse.Namespace(
        checkpoint=str(ck), level="R1", robot_id="A", template=str(ROOT / "robot" / "run_policy.py"), out=None,
        power_fwd=50, power_turn=50, t_fwd=0.2, t_turn=0.2, t_stop=0.2, t_settle=0.15, step_limit=6,
        mate_hold=1, greedy=True, no_mate=False, no_log=False)
    for k, v in over.items():
        setattr(args, k, v)
    out = tmp_path / "policy_A.py"
    out.write_text(b.build(args), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("policy_A", out)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return net, mod


def test_pure_python_logits_match_torch(tmp_path):
    _install_stubs()
    net, mod = _build_module(tmp_path)
    brain = mod.Brain()
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(40):
        x = rng.uniform(-1, 1, 32).astype(np.float32)
        ref = net.actor(torch.from_numpy(x)).detach().numpy()
        got = np.array(brain.logits(list(map(float, x))))
        worst = max(worst, float(np.abs(ref - got).max()))
    assert worst < 5e-3


def test_brain_follows_torch_policy_in_simulation(tmp_path):
    _install_stubs()
    net, mod = _build_module(tmp_path, seed=3)
    from cataclysm.train.ppo_policy import PPOPolicy
    ref = PPOPolicy(net, 4, deterministic=True)
    env = SwarmEnv(load_env_config("R1"))
    brains = {}
    same = total = 0
    for ep in range(3):
        obs, _ = env.reset(seed=ep)
        ref.reset()
        brains = {a: mod.Brain() for a in env.possible_agents}
        while env.agents:
            want = ref.act(obs)
            got = {a: brains[a].act(list(map(float, obs[a]))) for a in obs}
            same += sum(want[a] == got[a] for a in want)
            total += len(want)
            obs, *_ = env.step(want)
    assert same / total > 0.98


def test_run_policy_with_stub_hardware(tmp_path, monkeypatch, capsys):
    log = _install_stubs(light=40, obstacle=True, received="B")
    monkeypatch.setattr("time.sleep", lambda s: None)
    _, mod = _build_module(tmp_path)
    mod.run_policy()
    out = capsys.readouterr().out
    assert out.count("STEP,A,") == 6
    assert "END,A,6," in out
    assert log["drive"][-1] == "stop"
    assert "A" in log["ir_sent"]
    robot = mod.Robot()
    obs = robot.sense()
    assert obs[0] == 0.0 and abs(obs[1] - 0.4) < 1e-9 and obs[3] == 1.0 and obs[7] == 1.0


def test_own_beacon_is_ignored(tmp_path):
    _install_stubs(received="A")
    _, mod = _build_module(tmp_path)
    assert mod.Robot().sense()[3] == 0.0


def test_no_mate_build_gives_zero_flag(tmp_path):
    _install_stubs(received="B")
    _, mod = _build_module(tmp_path, no_mate=True)
    assert mod.Robot().sense()[3] == 0.0


def test_scan_go_port_matches_numpy_baseline(tmp_path):
    from cataclysm.baselines.scan_go import ScanAndGo

    _install_stubs()
    b = _load_builder()
    args = argparse.Namespace(
        checkpoint=None, level="R1", robot_id="A", template=str(ROOT / "robot" / "run_policy.py"), out=None,
        power_fwd=50, power_turn=50, t_fwd=0.2, t_turn=0.2, t_stop=0.2, t_settle=0.15, step_limit=6,
        mate_hold=1, greedy=False, no_mate=False, no_log=False, baseline="scan_go")
    out = tmp_path / "scan_A.py"
    out.write_text(b.build(args), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("scan_A", out)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ref, port = ScanAndGo(), mod.ScanGo()
    rng = np.random.default_rng(5)
    heading, acts = 0.0, []
    for step in range(220):
        light = 0.05 + 0.4 * max(np.cos(heading - 1.0), 0.0) ** 1.15 + 0.001 * step * 0
        o = np.zeros(8, dtype=np.float32)
        o[0], o[1] = 1.0, light
        a_ref = ref.act({"h": o})["h"]
        a_port = port.act(list(map(float, o)))
        assert a_ref == a_port, f"крок {step}: {a_ref} != {a_port}"
        acts.append(a_ref)
        heading += np.deg2rad(30) * (a_ref == 1) - np.deg2rad(30) * (a_ref == 2)
    assert {0, 1} <= set(acts)
