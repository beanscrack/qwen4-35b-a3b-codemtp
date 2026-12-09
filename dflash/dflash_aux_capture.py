"""dflash_aux_capture.py - capture the Qwen4 target's DFlash2 tap features as SpecForge offline records.

Hooks Qwen4ExpModel.forward in the local overlay tree (/tmp/q4-dflash/vllm), whose model already appends the
HC-mixed attention input `block_input` of every layer in `aux_hidden_state_layers` (the taps vLLM serves the
RadixArk drafter with: drafter target_layer_ids + 1).

Inert unless DFLASH_CAPTURE_DIR is set. For one armed request it turns the taps on for that prefill only,
saves the record, and returns the plain hidden states, so the server stays a normal target-only server.

ARM protocol (client writes $DFLASH_CAPTURE_DIR/ARM before each request):
  line 1: output path of the record (.ckpt)
  line 2: prompt length P (loss_mask = 1 from position P on)
  line 3: number of tokens T expected (the hook refuses other lengths)
Record (torch.save dict), the SpecForge offline DFlash layout:
  input_ids [T] int64, loss_mask [T] int64, aux_hidden_state [T, 5*2048] bfloat16
"""

from __future__ import annotations

import functools
import importlib.abc
import json
import os
import sys
import time

ENV_DIR = "DFLASH_CAPTURE_DIR"
TAPS = tuple(int(x) for x in os.environ.get("DFLASH_CAPTURE_TAPS", "20,24,28,32,36").split(","))
TARGET_MODULE = "vllm.models.qwen4_exp.nvidia.model"
TARGET_CLASS = "Qwen4ExpModel"
TAG = "[dflash-aux-capture]"
_STATE = {"installed": False}


def _log(msg):
    sys.stderr.write(f"{TAG} pid={os.getpid()} {msg}\n")
    sys.stderr.flush()


def _append(base, obj):
    try:
        with open(os.path.join(base, "saves.log"), "a") as f:
            f.write(json.dumps(obj) + "\n")
    except Exception:
        pass


def _read_arm(base):
    arm = os.path.join(base, "ARM")
    try:
        with open(arm) as f:
            lines = [ln.strip() for ln in f.read().splitlines()]
    except FileNotFoundError:
        return None
    return {"path": lines[0], "P": int(lines[1]), "T": int(lines[2]), "arm": arm}


def _save(aux, input_ids, arm, base):
    import torch

    T = arm["T"]
    t0 = time.time()
    feats = torch.cat([a[:T] for a in aux], dim=-1).to(torch.bfloat16)
    nonfinite = int((~torch.isfinite(feats.float())).sum().item())
    ids = input_ids.reshape(-1)[:T].to(torch.int64)
    mask = torch.zeros(T, dtype=torch.int64)
    mask[arm["P"]:] = 1
    rec = {"input_ids": ids.to("cpu", copy=True), "loss_mask": mask,
           "aux_hidden_state": feats.to("cpu", copy=True)}
    os.makedirs(os.path.dirname(arm["path"]), exist_ok=True)
    tmp = arm["path"] + ".tmp"
    torch.save(rec, tmp)
    os.replace(tmp, arm["path"])
    os.replace(arm["arm"], arm["arm"] + ".done")
    _append(base, {"event": "save", "path": arm["path"], "T": T, "P": arm["P"], "shape": list(feats.shape),
                   "nonfinite": nonfinite, "seconds": round(time.time() - t0, 3), "time": time.time()})


def _wrap_forward(orig):
    @functools.wraps(orig)
    def forward(self, input_ids, positions, *args, **kwargs):
        base = os.environ.get(ENV_DIR)
        arm = None
        if base and int(positions.shape[-1]) > 1 and os.path.exists(os.path.join(base, "ARM")):
            try:
                arm = _read_arm(base)
            except Exception as exc:
                _log(f"bad ARM: {exc}")
            if arm is not None and int(positions.shape[-1]) != arm["T"]:
                _append(base, {"event": "skip", "T_forward": int(positions.shape[-1]), "T_arm": arm["T"]})
                arm = None
        if arm is None:
            return orig(self, input_ids, positions, *args, **kwargs)
        saved_layers = self.aux_hidden_state_layers
        self.aux_hidden_state_layers = TAPS
        try:
            out = orig(self, input_ids, positions, *args, **kwargs)
        finally:
            self.aux_hidden_state_layers = saved_layers
        if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], list):
            hidden, aux = out
            try:
                if len(aux) != len(TAPS):
                    raise RuntimeError(f"got {len(aux)} taps, expected {len(TAPS)}")
                _save(aux, input_ids, arm, base)
            except Exception as exc:
                _log(f"capture failed: {type(exc).__name__}: {exc}")
                _append(base, {"event": "error", "error": f"{type(exc).__name__}: {exc}"})
            return hidden
        _append(base, {"event": "error", "error": f"forward returned {type(out).__name__}, no taps"})
        return out

    forward._dflash_aux_capture = True
    return forward


def _apply(module):
    cls = getattr(module, TARGET_CLASS, None)
    if cls is None:
        _log(f"{TARGET_MODULE} has no {TARGET_CLASS}")
        return
    if not getattr(cls.forward, "_dflash_aux_capture", False):
        cls.forward = _wrap_forward(cls.forward)
    _log(f"patched {TARGET_CLASS}.forward, taps={TAPS}")


class _PostImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self, hooks):
        self._hooks = dict(hooks)
        self._busy = set()

    def find_spec(self, fullname, path=None, target=None):
        hook = self._hooks.get(fullname)
        if hook is None or fullname in self._busy:
            return None
        self._busy.add(fullname)
        try:
            spec = None
            for finder in sys.meta_path:
                if finder is self or getattr(finder, "find_spec", None) is None:
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    break
        finally:
            self._busy.discard(fullname)
        loader = getattr(spec, "loader", None)
        if spec is None or loader is None or not hasattr(loader, "exec_module"):
            return spec
        orig_exec = loader.exec_module

        def exec_module(module, _orig=orig_exec, _hook=hook, _name=fullname, _self=self):
            _orig(module)
            try:
                _hook(module)
            finally:
                _self._hooks.pop(_name, None)
                if not _self._hooks and _self in sys.meta_path:
                    sys.meta_path.remove(_self)

        loader.exec_module = exec_module
        return spec


def install():
    if not os.environ.get(ENV_DIR) or _STATE["installed"]:
        return
    mod = sys.modules.get(TARGET_MODULE)
    if mod is not None and not getattr(getattr(mod, "__spec__", None), "_initializing", False):
        _apply(mod)
    else:
        sys.meta_path.insert(0, _PostImportFinder({TARGET_MODULE: _apply}))
    _STATE["installed"] = True
    _log(f"armed dir={os.environ[ENV_DIR]}")
