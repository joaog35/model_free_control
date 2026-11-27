"""Configuration for two independent feedback MIONets.

The original DeepONet configuration is a valid starting point. Dataset identity
is still computed by operator_config, so existing teacher .npz files are reused.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from operator_config import default_config, resolve_config, positive_integer, _merge


EXTRA_LOSS = {"cost_gap_weight": 0.25}
COSTATE = {
    "enabled": True, "supervision_weight": 1.0, "adjoint_weight": 0.1,
    "terminal_weight": 1.0, "optimality_weight": 0.1,
    "boundary_weight": 1.0, "scale": None,
    "points_per_batch": 256, "adjoint_steps_per_batch": 16,
}
NETWORK = {"state_hidden": None, "reference_hidden": None,
           "context_hidden": [32, 32], "trunk_hidden": None, "latent_dim": None}
MIONET = {"control": copy.deepcopy(NETWORK), "costate": copy.deepcopy(NETWORK),
          "hard_costate_boundary": True}
MIONET["control"]["architecture"] = "product"
FEEDBACK = {
    "critic_updates_per_step": 1, "replay_every_steps": 4,
    "replay_start": "random", "window_cache_cases": 8,
    "normalization_samples": 1024, "bootstrap_detach": True,
    "physics_on_replay_weight": 1.0,
    "replay_adjoint": "one_step",
}
CONTROL_SAMPLING = {
    "mode": "current", "initial_fraction": 0.1, "initial_weight": 0.4,
    "adaptive_weight": 0.4, "uniform_weight": 0.2,
    "bins": 32, "ema_decay": 0.9, "warmup_epochs": 5, "epsilon": 1e-8,
}
HAMILTONIAN = {"alpha": 0.0, "beta": 0.0, "critic_steps": 400, "batch_size": 256,
               "width": 128, "learning_rate": 0.001, "replay_cases": 4, "neighborhood_std": 0.01}
DAGGER = {"enabled": False, "fraction": 0.25, "labels_path": None,
          "collection_cases": 12, "steps_per_case": 4, "seed": 701}


def base_config(config):
    result = copy.deepcopy(config)
    for key in ("mionet", "feedback", "costate", "control_sampling", "dagger", "hamiltonian"):
        result.pop(key, None)
    for key in EXTRA_LOSS:
        result.get("loss", {}).pop(key, None)
    return result


def resolve_mionet_config(supplied=None):
    supplied = copy.deepcopy(supplied or {})
    extra = {key: supplied.pop(key, {}) for key in ("costate", "mionet", "feedback", "control_sampling", "dagger", "hamiltonian")}
    loss = supplied.setdefault("loss", {})
    extra_loss = {key: loss.pop(key, value) for key, value in EXTRA_LOSS.items()}
    # The baseline validator requires a control/state/cost loss. A MIONet actor
    # may instead be trained only with the projected Pontryagin condition.
    original_values = [loss.get(k, default_config()["loss"][k])
                       for k in ("control_weight", "state_weight", "cost_weight")]
    original_losses_zero = all(isinstance(v, (int, float)) and not isinstance(v, bool) and v == 0
                               for v in original_values)
    if original_losses_zero:
        loss["control_weight"] = 1.0
    config = resolve_config(supplied)
    if original_losses_zero:
        config["loss"]["control_weight"] = 0.0
    config["loss"].update(extra_loss)
    for key, defaults in (("costate", COSTATE), ("mionet", MIONET), ("feedback", FEEDBACK),
                          ("control_sampling", CONTROL_SAMPLING), ("dagger", DAGGER), ("hamiltonian", HAMILTONIAN)):
        config[key] = _merge(defaults, extra[key], key)
    h = config['hamiltonian']
    for name in ('alpha', 'beta', 'learning_rate', 'neighborhood_std'):
        value = h[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError('hamiltonian.'+name+' must be finite and nonnegative.')
    for name in ('critic_steps', 'batch_size', 'width', 'replay_cases'):
        positive_integer(h[name], 'hamiltonian.'+name)
    if h['learning_rate'] == 0:
        raise ValueError('hamiltonian.learning_rate must be positive.')
    if (h['alpha'] or h['beta']) and config['training']['selection_metric'] != 'mean_cost':
        raise ValueError('Hamiltonian refinement requires validation mean_cost selection.')
    d = config["dagger"]
    if not isinstance(d["enabled"], bool):
        raise ValueError("dagger.enabled must be boolean.")
    if isinstance(d["fraction"], bool) or not isinstance(d["fraction"], (int, float)) or not math.isfinite(d["fraction"]) or not 0 <= d["fraction"] < 1:
        raise ValueError("dagger.fraction must be in [0,1).")
    for name in ("collection_cases", "steps_per_case"):
        positive_integer(d[name], "dagger." + name)
    if d["steps_per_case"] > 4:
        raise ValueError("The pilot supports at most four distinct steps per case.")
    if isinstance(d["seed"], bool) or not isinstance(d["seed"], int) or d["seed"] < 0:
        raise ValueError("dagger.seed must be a nonnegative integer.")
    if d["labels_path"] is not None and not isinstance(d["labels_path"], str):
        raise ValueError("dagger.labels_path must be a string or null.")
    if d["enabled"] and (config["mionet"]["control"]["architecture"] != "additive" or
                         config["feedback"]["replay_adjoint"] != "reconstructed" or
                         config["control_sampling"]["mode"] != "adaptive"):
        raise ValueError("DAgger requires additive control, reconstructed costate and adaptive control sampling.")
    if d["enabled"] and config["loss"]["control_weight"] <= 0:
        raise ValueError("DAgger requires a positive supervised control loss weight.")
    sampling = config["control_sampling"]
    if sampling["mode"] not in ("current", "initial", "adaptive"):
        raise ValueError("control_sampling.mode must be current, initial or adaptive.")
    for name in ("initial_fraction", "initial_weight", "adaptive_weight", "uniform_weight", "ema_decay", "epsilon"):
        value = sampling[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"control_sampling.{name} must be finite and nonnegative.")
    if not 0 < sampling["initial_fraction"] < 1 or not 0 <= sampling["ema_decay"] < 1 or sampling["epsilon"] <= 0:
        raise ValueError("Invalid initial_fraction, ema_decay or epsilon in control_sampling.")
    if not math.isclose(sum(sampling[k] for k in ("initial_weight", "adaptive_weight", "uniform_weight")), 1., abs_tol=1e-9):
        raise ValueError("control_sampling mixture weights must sum to one.")
    positive_integer(sampling["bins"], "control_sampling.bins")
    if sampling["bins"] > 32:
        raise ValueError("control_sampling.bins must be at most 32.")
    if isinstance(sampling["warmup_epochs"], bool) or not isinstance(sampling["warmup_epochs"], int) or sampling["warmup_epochs"] < 0:
        raise ValueError("control_sampling.warmup_epochs must be a nonnegative integer.")
    if config["costate"]["enabled"] is not True:
        raise ValueError("Both MIONets are required. Use the original DeepONet runner for the baseline.")
    for group, names in (("loss", EXTRA_LOSS), ("costate", (
            "supervision_weight", "adjoint_weight", "terminal_weight",
            "optimality_weight", "boundary_weight")),
            ("feedback", ("physics_on_replay_weight",))):
        for name in names:
            value = config[group][name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{group}.{name} must be finite and nonnegative.")
    scale = config["costate"]["scale"]
    if scale is not None and (isinstance(scale, bool) or not isinstance(scale, (int, float))
                              or not math.isfinite(scale) or scale <= 0):
        raise ValueError("costate.scale must be null or finite and positive.")
    for name in ("points_per_batch", "adjoint_steps_per_batch"):
        positive_integer(config["costate"][name], "costate." + name)
    for name in ("critic_updates_per_step", "replay_every_steps", "window_cache_cases", "normalization_samples"):
        positive_integer(config["feedback"][name], "feedback." + name)
    if config["feedback"]["replay_start"] not in ("initial", "random"):
        raise ValueError("feedback.replay_start must be initial or random.")
    if config["feedback"]["replay_adjoint"] not in ("one_step", "reconstructed"):
        raise ValueError("feedback.replay_adjoint must be one_step or reconstructed.")
    for group, name in (("feedback", "bootstrap_detach"), ("mionet", "hard_costate_boundary")):
        if not isinstance(config[group][name], bool):
            raise ValueError(f"{group}.{name} must be boolean.")
    for network in ("control", "costate"):
        for name, value in config["mionet"][network].items():
            if name == "architecture":
                if value not in ("product", "additive"):
                    raise ValueError("mionet.control.architecture must be product or additive.")
                continue
            if value is None:
                continue
            if name == "latent_dim":
                positive_integer(value, f"mionet.{network}.{name}")
            else:
                if not isinstance(value, list) or not value:
                    raise ValueError(f"mionet.{network}.{name} must be null or a nonempty width array.")
                for width in value:
                    positive_integer(width, f"mionet.{network}.{name}")
    c, l = config["costate"], config["loss"]
    if sum(c[k] for k in ("supervision_weight", "adjoint_weight", "terminal_weight")) == 0:
        raise ValueError("The costate network needs at least one positive training weight.")
    if sum(l[k] for k in ("control_weight", "state_weight", "cost_weight", "cost_gap_weight")) + c["optimality_weight"] == 0:
        raise ValueError("The control network needs at least one positive training weight.")
    return config


def default_mionet_config():
    return resolve_mionet_config(default_config())


def load_mionet_config(path=None):
    return resolve_mionet_config(None if path is None else json.loads(Path(path).read_text(encoding="utf-8")))
