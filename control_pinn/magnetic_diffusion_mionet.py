"""Train/evaluate two independent MIONets for closed-loop optimal control.

Place these files alongside the original DeepONet modules. Examples:
  python magnetic_diffusion_mionet.py --config config_mionet.json --mode all
  python magnetic_diffusion_mionet.py --config config_mionet.json --mode all --dataset results_deeponet/dataset.npz
  python magnetic_diffusion_mionet.py --mode evaluate --checkpoint results_mionet/mionet.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import resource
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from deeponet_model import runtime, physical_weight_factor
from magnetic_diffusion_numeric import (ProblemConfig,
    rollout_policy, save_results, solve_magnetic_ipopt)
from operator_config import SERIES_KEYS, dataset_signature, evaluation_problem, write_json
from operator_data import generate_dataset, save_npz
from mionet_config import base_config, default_mionet_config, load_mionet_config, resolve_mionet_config
from mionet_data import FeedbackData
from mionet_model import CoupledMIONet, FeedbackPlant, reference_windows
from mionet_sampling import ControlTimeSampler


ARCHITECTURE = "two_independent_feedback_mionets"
TERMS = ("control_loss", "state_loss", "cost_loss", "cost_gap_loss",
         "costate_loss", "adjoint_loss", "terminal_loss", "boundary_loss", "optimality_loss",
         "hamiltonian_mean", "hamiltonian_relu", "hamiltonian_positive_fraction")


def actor_loss(terms, config, factor=1.0):
    l, c = config["loss"], config["costate"]
    return (config["hamiltonian"]["alpha"] * terms["hamiltonian_mean"] +
        config["hamiltonian"]["beta"] * terms["hamiltonian_relu"] +
        l["control_weight"] * terms["control_loss"] + factor * (
        l["state_weight"] * terms["state_loss"] + l["cost_weight"] * terms["cost_loss"] +
        l["cost_gap_weight"] * terms["cost_gap_loss"] + c["optimality_weight"] * terms["optimality_loss"]))


def critic_loss(terms, config):
    c = config["costate"]
    return (c["supervision_weight"] * terms["costate_loss"] +
            c["adjoint_weight"] * terms["adjoint_loss"] +
            c["terminal_weight"] * terms["terminal_loss"] +
            c["boundary_weight"] * terms["boundary_loss"])


def zeros(ref):
    return {name: ref.new_zeros(()) for name in TERMS}


def critic_terms(model, plant, batch, terminal, positions=None):
    """Hold u and states fixed. The adjoint has its own optimizer/gradients."""
    terms = zeros(model.cost_scale)
    p = plant.field(model.costate, batch["states"], batch["windows"], batch["steps"], plant.x_state)
    if "replay_target_p" in batch:
        target = batch["replay_target_p"].detach()
    else:
        with torch.no_grad():
            u = plant.field(model.control, batch["states"], batch["windows"], batch["steps"])
            following_state = plant.transition(batch["states"], u, batch["steps"])
        following = plant.field(model.costate, following_state, batch["next_windows"], batch["steps"] + 1, plant.x_state)
        if model.config["feedback"]["bootstrap_detach"]:
            following = following.detach()
        target = plant.adjoint_target(batch["states"], batch["references"], following)
    scale = model.costate.output_scale
    terms["adjoint_loss"] = ((p - target) / scale).square().mean()
    if batch["target_p"] is not None:
        use = slice(None) if positions is None else positions
        terms["costate_loss"] = ((p[:, use] - batch["target_p"][:, use]) / scale).square().mean()
    p_terminal = plant.field(model.costate, terminal["states"], terminal["windows"], terminal["steps"], plant.x_state)
    terms["terminal_loss"] = ((p_terminal - plant.terminal_target(terminal["states"], terminal["references"])) / scale).square().mean()
    boundary = plant.field(model.costate, batch["states"], batch["windows"], batch["steps"], plant.x_boundary)
    terms["boundary_loss"] = (boundary / scale).square().mean()
    return terms


def policy_terms(model, plant, batch, supervised=True, positions=None,
                 supervision_batch=None, control_observer=None):
    """Stopgrad on the costate-derived target keeps the two updates separate."""
    terms = zeros(model.cost_scale)
    action = plant.field(model.control, batch["states"], batch["windows"], batch["steps"])
    with torch.no_grad():
        following_state = plant.transition(batch["states"], action.detach(), batch["steps"])
        following = plant.field(model.costate, following_state, batch["next_windows"], batch["steps"] + 1, plant.x_state)
        target = plant.projected_target(following)
    terms["optimality_loss"] = ((action - target) / model.control.output_scale).square().mean()
    if supervised:
        supervised_batch = batch if supervision_batch is None else supervision_batch
        supervised_action = action if supervision_batch is None else plant.field(
            model.control, supervised_batch["states"], supervised_batch["windows"], supervised_batch["steps"])
        use = slice(None) if positions is None else positions
        terms["control_loss"] = ((supervised_action[:, use] - supervised_batch["target_u"][:, use]) / model.control.output_scale).square().mean()
        if control_observer is not None:
            control_observer((supervised_action.detach() - supervised_batch["target_u"].detach()).square().mean(-1))
    return terms


def field_trajectory(model, plant, network, states, windows, chunk=4096, x=None):
    b, nt, n = states.shape
    x = plant.x_state if x is None else x
    per_chunk = max(1, chunk // len(x))
    state = states.reshape(-1, n)
    window = windows.reshape(b * nt, -1)
    step = torch.arange(nt, device=states.device).repeat(b)
    parts = [plant.field(network, state[i:i + per_chunk], window[i:i + per_chunk],
                         step[i:i + per_chunk], x) for i in range(0, b * nt, per_chunk)]
    return torch.cat(parts).reshape(b, nt, len(x))


@torch.no_grad()
def assess(model, plant, data, indices, rows=None):
    """Full closed-loop replay on exactly the same TRAIN/validation/TEST splits."""
    model.eval()
    config, ref, p = model.config, model.cost_scale, model.problem
    sums = dict.fromkeys(TERMS, 0.0)
    stats = dict(u2=0., utarget2=0., z2=0., ztarget2=0., p2=0., ptarget2=0.,
                 umax=0., zmax=0., pmax=0., cost=0., gap_abs=0., gap2=0., dynamics=0.)
    split = max(1, int(np.ceil(config["control_sampling"]["initial_fraction"] * p.n_steps)))
    split_errors = {key: [0., 0] for key in ("supervised_initial", "supervised_remaining", "closed_loop_initial", "closed_loop_remaining")}
    batch_size = config["loss"]["rollout_batch_size"]
    chunk = config["training"]["prediction_chunk"]
    for start in range(0, len(indices), batch_size):
        selection = np.asarray(indices[start:start + batch_size], int)
        initial, reference, teacher_states, teacher_u, windows = data.trajectory(selection, ref)
        controls, states = plant.rollout(model.control, initial, windows)
        costs = plant.costs(controls, states, reference)
        p_replay = field_trajectory(model, plant, model.costate, states, windows, chunk)
        p_teacher = field_trajectory(model, plant, model.costate, teacher_states, windows, chunk)
        target_p = data.convert(data.costates(selection), ref)
        teacher_action = field_trajectory(model, plant, model.control, teacher_states, windows, chunk, plant.x_control)[:, :-1]
        errors_u, errors_z, errors_p = controls - teacher_u, states - teacher_states, p_teacher - target_p
        for prefix, error in (("supervised", teacher_action-teacher_u), ("closed_loop", errors_u)):
            for name, part in (("initial", error[:, :split]), ("remaining", error[:, split:])):
                split_errors[prefix + "_" + name][0] += float(part.square().sum())
                split_errors[prefix + "_" + name][1] += part.numel()
        terms = zeros(ref)
        terms["control_loss"] = ((teacher_action - teacher_u) / model.control.output_scale).square().mean()
        terms["state_loss"] = plant.state_errors(states, teacher_states).mean() / model.cost_scale
        terms["cost_loss"] = costs.mean() / model.cost_scale
        teacher_costs = data.convert(data.data["J"][selection], ref)
        terms["cost_gap_loss"] = ((costs - teacher_costs) / model.cost_scale).square().mean()
        terms["costate_loss"] = (errors_p / model.costate.output_scale).square().mean()
        adjoint = plant.adjoint_target(states[:, :-1], reference[:, :-1], p_replay[:, 1:])
        terms["adjoint_loss"] = ((p_replay[:, :-1] - adjoint) / model.costate.output_scale).square().mean()
        terms["terminal_loss"] = ((p_replay[:, -1] - plant.terminal_target(states[:, -1], reference[:, -1])) /
                                  model.costate.output_scale).square().mean()
        terms["optimality_loss"] = ((controls - plant.projected_target(p_replay[:, 1:])) / model.control.output_scale).square().mean()
        if config["mionet"]["hard_costate_boundary"]:
            terms["boundary_loss"] = ref.new_zeros(())
        else:
            boundary = field_trajectory(model, plant, model.costate, states, windows, chunk, plant.x_boundary)
            terms["boundary_loss"] = (boundary / model.costate.output_scale).square().mean()
        for name in TERMS:
            sums[name] += float(terms[name]) * len(selection)
        for prefix, error, target in (("u", errors_u, teacher_u), ("z", errors_z, teacher_states), ("p", errors_p, target_p)):
            stats[prefix + "2"] += float(error.square().sum())
            stats[prefix + "target2"] += float(target.square().sum())
            stats[prefix + "max"] = max(stats[prefix + "max"], float(error.abs().max()))
        residual = states[:, 1:] - (states[:, :-1] @ plant.Ad.T + controls @ plant.Bd.T + plant.offsets)
        stats["dynamics"] = max(stats["dynamics"], float(residual.abs().max()))
        costs_np = costs.cpu().numpy().astype(float)
        gaps = costs_np - data.data["J"][selection]
        stats["cost"] += float(costs_np.sum())
        stats["gap_abs"] += float(np.abs(gaps).sum())
        stats["gap2"] += float(np.square(gaps).sum())
        if rows is not None:
            for j, index in enumerate(selection):
                jc = float(data.data["J"][index])
                rows.append(dict(case_index=int(index), cost=float(costs_np[j]), teacher_cost=jc,
                                 cost_gap=float(gaps[j]), relative_cost_gap=float(gaps[j] / abs(jc))
                                 if abs(jc) > config["loss"]["scale_floor"] else None,
                                 control_rmse=float(errors_u[j].square().mean().sqrt()),
                                 state_rmse=float(errors_z[j].square().mean().sqrt())))
    count = len(indices)
    if not count:
        raise ValueError("Cannot assess an empty partition.")
    mean_cost, mean_teacher = stats["cost"] / count, float(np.mean(data.data["J"][indices]))
    ratio = lambda a, b: math.sqrt(a / b) if b > 1e-24 else None
    terms = {name: value / count for name, value in sums.items()}
    metrics = dict(cases=count, feedback=True, mean_cost=mean_cost, mean_teacher_cost=mean_teacher,
                   mean_cost_gap=mean_cost - mean_teacher,
                   relative_mean_cost_gap=(mean_cost - mean_teacher) / abs(mean_teacher)
                   if abs(mean_teacher) > config["loss"]["scale_floor"] else None,
                   mean_absolute_cost_gap=stats["gap_abs"] / count, cost_gap_rmse=math.sqrt(stats["gap2"] / count),
                   mse=stats["u2"] / data.data["U"][indices].size,
                   rmse=math.sqrt(stats["u2"] / data.data["U"][indices].size),
                   control_rmse=math.sqrt(stats["u2"] / data.data["U"][indices].size),
                   relative_l2=ratio(stats["u2"], stats["utarget2"]), max_absolute_error=stats["umax"],
                   state_rmse=math.sqrt(stats["z2"] / data.data["X"][indices].size),
                   state_relative_l2=ratio(stats["z2"], stats["ztarget2"]), state_max_absolute_error=stats["zmax"],
                   costate_rmse=math.sqrt(stats["p2"] / data.data["X"][indices].size),
                   costate_relative_l2=ratio(stats["p2"], stats["ptarget2"]), costate_max_absolute_error=stats["pmax"],
                   max_dynamics_residual=stats["dynamics"], state_boundary_max_abs=0., **terms,
                   actor_loss=float(actor_loss(terms, config)), critic_loss=float(critic_loss(terms, config)),
                   total_loss=float(actor_loss(terms, config) + critic_loss(terms, config)))
    metrics.update({key + "_control_rmse": math.sqrt(value/count) if count else None
                    for key, (value, count) in split_errors.items()})
    if any(v is not None and isinstance(v, (int, float)) and not math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError("Non-finite closed-loop validation metrics.")
    return metrics


def save_checkpoint(model, path, epoch, metrics):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    metric = model.config["training"]["selection_metric"]
    key = "mse" if metric == "control_mse" else metric
    torch.save(dict(format_version=1, architecture=ARCHITECTURE, config=model.config,
                    dataset_signature=dataset_signature(base_config(model.config)),
                    best_epoch=epoch, selection_metric=metric, selection_score=metrics[key],
                    validation_mean_cost=metrics["mean_cost"], validation_mse=metrics["mse"],
                    state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}), temporary)
    os.replace(temporary, path)


def load_operator(path, device="auto"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != ARCHITECTURE or checkpoint.get("format_version") != 1:
        raise ValueError("This is not a two-MIONet feedback checkpoint. Train it with this runner first.")
    config = resolve_mionet_config(checkpoint["config"])
    target, dtype = runtime(config["training"], device)
    model = CoupledMIONet(config).to(device=target, dtype=dtype)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    info = {key: checkpoint[key] for key in ("best_epoch", "selection_metric", "selection_score",
                                           "validation_mean_cost", "validation_mse", "dataset_signature")}
    return FeedbackOperator(model, info)


class FeedbackOperator:
    def __init__(self, model, checkpoint_info=None):
        self.model, self.config, self.checkpoint_info = model, model.config, checkpoint_info or {}
        ref = model.cost_scale
        self.plant = FeedbackPlant(model.problem, self.config["sensors"]).to(device=ref.device, dtype=ref.dtype)

    def check_problem(self, problem):
        source, expected = asdict(problem), asdict(self.model.problem)
        ignore = set(SERIES_KEYS) | {"seed", "ipopt_tol", "ipopt_max_iter", "ipopt_print_level"}
        if any(source[k] != expected[k] for k in expected if k not in ignore):
            raise ValueError("Inference dynamics, mesh, horizon and objective must match the checkpoint.")

    @torch.no_grad()
    def action(self, state, future_reference, remaining_time):
        """Online API: interior FEM state, sampled future reference, H [seconds].

        future_reference shape=(reference_times,reference_points), with times
        t+alpha*(T-t), alpha evenly spaced in [0,1]. No solver runs online.
        """
        ref, p = self.model.cost_scale, self.model.problem
        state, future_reference = np.asarray(state), np.asarray(future_reference)
        expected = (self.config["sensors"]["reference_times"], self.config["sensors"]["reference_points"])
        if state.shape != (p.n_elements - 1,) or future_reference.shape != expected:
            raise ValueError(f"Expected state {(p.n_elements-1,)} and future_reference {expected}.")
        if not np.isfinite(state).all() or not np.isfinite(future_reference).all() or not math.isfinite(remaining_time):
            raise ValueError("Online inputs must be finite.")
        if not p.dt - 1e-10 <= remaining_time <= p.T + 1e-10:
            raise ValueError("remaining_time must be in [dt,T]; there is no action at t=T.")
        remaining_steps = round(remaining_time / p.dt)
        if not np.isclose(remaining_steps * p.dt, remaining_time, rtol=1e-9, atol=1e-10):
            raise ValueError("remaining_time must lie on the configured time grid.")
        cast = lambda a: torch.as_tensor(a, device=ref.device, dtype=ref.dtype)
        sensors = self.plant.sensors(cast(state)[None])
        return self.model.control(sensors, cast(future_reference.reshape(1, -1)),
                                  cast([remaining_time]), self.plant.x_control)[0].cpu().numpy()

    def rollout(self, problem, x0=None):
        self.check_problem(problem)
        windows = reference_windows(problem, self.config["sensors"])
        shape = (self.config["sensors"]["reference_times"], self.config["sensors"]["reference_points"])
        def policy(observation, now):
            k = int(round(now / problem.dt))
            return self.action(observation[:problem.n_elements - 1], windows[k].reshape(shape), problem.T - k * problem.dt)
        started = time.perf_counter()
        result = rollout_policy(problem, policy, x0=x0)
        result.update(method="two_mionets_closed_loop", feedback=True,
                      inference_seconds=time.perf_counter() - started,
                      costate_definition="M P_k is the state gradient of the relative-discount cost-to-go J_k",
                      controller_update="Current measured/simulated field is read at EVERY original time step")
        return result


def optimize(loss, optimizer, parameters, clip):
    if not torch.isfinite(loss):
        raise FloatingPointError("A training loss is not finite.")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True)
    optimizer.step()


def draw_teacher(data, config, rng, ref):
    indices = rng.choice(data.data["train_indices"], config["training"]["functions_per_batch"], replace=True)
    count = config["costate"]["adjoint_steps_per_batch"]
    steps = np.floor(rng.random(len(indices) * count) ** config["training"]["time_sampling_power"] * data.problem.n_steps).astype(int)
    repeated = np.repeat(indices, count)
    batch = data.snapshots(repeated, steps, ref)
    batch["case_indices"] = repeated
    return batch, data.terminals(indices, ref)


def draw_replay(data, buffer, config, rng, ref):
    indices, start, states, costates = buffer
    count = config["costate"]["adjoint_steps_per_batch"]
    local = rng.integers(0, states.shape[1] - 1, size=(len(indices), count))
    case = np.repeat(indices, count)
    selected = states[torch.arange(len(indices), device=states.device)[:, None],
                      torch.as_tensor(local, device=states.device)].reshape(-1, states.shape[-1]).cpu().numpy()
    batch = data.snapshots(case, (local + start).ravel(), ref, states=selected)
    if costates is not None:
        batch["replay_target_p"] = costates[torch.arange(len(indices), device=states.device)[:, None],
                                               torch.as_tensor(local, device=states.device)].reshape(-1, states.shape[-1]).detach()
    terminal = data.terminals(indices, ref, states=states[:, -1].cpu().numpy())
    return batch, terminal


@torch.no_grad()
def replay_cost_rows(model, plant, data, indices, batch_size=16):
    """Cost-only full feedback evaluation, without value/costate network queries."""
    was_training = model.training
    model.eval()
    rows = []
    for start in range(0, len(indices), batch_size):
        selected = np.asarray(indices[start:start+batch_size], int)
        initial, references, _, _, windows = data.trajectory(selected, model.cost_scale)
        controls, states = plant.rollout(model.control, initial, windows)
        costs = plant.costs(controls, states, references).cpu().numpy()
        rows.extend(dict(case_index=int(c), cost=float(cost), teacher_cost=float(data.data['J'][c])) for c,cost in zip(selected,costs))
    model.train(was_training)
    return rows


def train_operator(config, dataset_path, directory, initial_checkpoint=None, record_replay_history=False):
    config = resolve_mionet_config(config)
    directory = Path(directory)
    if initial_checkpoint and Path(initial_checkpoint).resolve() in {(directory/'mionet.pt').resolve(), (directory/'mionet_last.pt').resolve()}:
        raise ValueError('Use a separate output directory to preserve the reference checkpoint.')
    directory.mkdir(parents=True, exist_ok=True)
    settings, l, c, f = (config[k] for k in ("training", "loss", "costate", "feedback"))
    device, dtype = runtime(settings)
    torch.manual_seed(settings["seed"])
    np.random.seed(settings["seed"])
    model = CoupledMIONet(config).to(device=device, dtype=dtype)
    plant = FeedbackPlant(model.problem, config["sensors"]).to(device=device, dtype=dtype)
    data = FeedbackData(dataset_path, config, plant.numerical)
    from mionet_dagger import DaggerLabels, checkpoint_sha
    initial_sha = checkpoint_sha(initial_checkpoint) if initial_checkpoint else None
    if initial_checkpoint is None:
        if config["dagger"]["enabled"]:
            raise ValueError("DAgger must start from its collection checkpoint.")
        data.normalize(model, plant)
    else:
        source = load_operator(initial_checkpoint, str(device))
        for key in ("problem", "sensors", "model", "mionet"):
            if source.config[key] != config[key]:
                raise ValueError(f"Fine-tuning checkpoint differs in {key}.")
        if source.checkpoint_info["dataset_signature"] != str(data.data["signature"]):
            raise ValueError("Fine-tuning dataset differs from checkpoint.")
        model.load_state_dict(source.model.state_dict(), strict=True)
        if checkpoint_sha(initial_checkpoint) != initial_sha:
            raise ValueError("Fine-tuning checkpoint changed while loading.")
    value_profile = dict(created=False, creation_seconds=0., refresh_seconds=0., query_seconds=0., refresh_calls=0, query_calls=0, scalar_optimizer_updates=0)
    hamiltonian = None
    if config['hamiltonian']['alpha'] or config['hamiltonian']['beta']:
        if initial_checkpoint is None:
            raise ValueError('Hamiltonian refinement requires an initial policy checkpoint.')
        from mionet_hamiltonian import HamiltonianRound
        value_started = time.perf_counter()
        hamiltonian = HamiltonianRound(model, plant, data, directory, initial_sha)
        value_profile.update(created=True, creation_seconds=time.perf_counter()-value_started)
    labels = None
    if config["dagger"]["enabled"]:
        if not config["dagger"]["labels_path"]:
            raise ValueError("Set dagger.labels_path before training.")
        labels = DaggerLabels(config["dagger"]["labels_path"], data)
        if not labels.records:
            raise ValueError("No converged DAgger labels available.")
        if checkpoint_sha(initial_checkpoint) not in {r["sha"] for r in labels.records}:
            raise ValueError("No labels collected with this initial checkpoint.")
    dagger_rng = np.random.default_rng(settings["seed"] + 2903)
    dagger_profiles = 0
    rng = np.random.default_rng(settings["seed"])
    sampler = ControlTimeSampler(config, data.data["train_indices"], len(data.cases), model.problem.n_steps)
    actor_parameters, critic_parameters = list(model.control.parameters()), list(model.costate.parameters())
    make_optimizer = lambda params: torch.optim.Adam(params, lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    actor, critic = make_optimizer(actor_parameters), make_optimizer(critic_parameters)
    schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(opt, settings["epochs"], eta_min=settings["final_learning_rate"])
                  for opt in (actor, critic)]
    write_json(directory / "config_mionet_resolved.json", config)
    replay_history, replay_per_case = [], []
    def record_costs(epoch_number, split, measured):
        if not record_replay_history:
            return
        replay_per_case.extend(dict(epoch=epoch_number, split=split, **r) for r in measured)
        replay_history.append(dict(epoch=epoch_number, split=split, cases=len(measured),
                                   mean_cost=float(np.mean([r['cost'] for r in measured])),
                                   median_cost=float(np.median([r['cost'] for r in measured])),
                                   mean_teacher_cost=float(np.mean([r['teacher_cost'] for r in measured]))))
        for name, rows in (('replay_history.csv', replay_history), ('replay_per_case_history.csv', replay_per_case)):
            temporary = directory/(name+'.tmp')
            with temporary.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            temporary.replace(directory/name)
    initial_rows = [] if record_replay_history else None
    initial = assess(model, plant, data, data.data["validation_indices"], initial_rows)
    if record_replay_history:
        # Keep a common schema with cost-only replay rows.
        record_costs(0, 'validation', [{k:r[k] for k in ('case_index','cost','teacher_cost')} for r in initial_rows])
        record_costs(0, 'train', replay_cost_rows(model, plant, data, data.data['train_indices']))
    criterion = "mse" if settings["selection_metric"] == "control_mse" else settings["selection_metric"]
    best, best_epoch, epoch, global_step = initial[criterion], 0, 0, 0
    checkpoint = directory / "mionet.pt"
    save_checkpoint(model, checkpoint, 0, initial)
    history, validation_history, buffer = [], [{"epoch": 0, **initial}], None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    print(f"Training two independent MIONets on {device}; feedback=True; selection={criterion}; "
          f"u_parameters={sum(v.numel() for v in actor_parameters)}, P_parameters={sum(v.numel() for v in critic_parameters)}", flush=True)
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        sampler.begin_epoch()
        if hamiltonian is not None:
            value_started = time.perf_counter()
            hamiltonian.refresh(model, epoch)
            value_profile['refresh_seconds'] += time.perf_counter()-value_started
            value_profile['refresh_calls'] += 1
            value_profile['scalar_optimizer_updates'] += config['hamiltonian']['critic_steps']
            if epoch == 1:
                hamiltonian.save_selected(checkpoint, 0, 1)
        aggregate = dict.fromkeys((*TERMS, "actor_loss", "critic_loss"), 0.)
        replay_updates = 0
        factor = physical_weight_factor(config, epoch)
        if l["control_weight"] == 0:
            factor = 1.0
        for iteration in range(settings["steps_per_epoch"]):
            global_step += 1
            batch, terminal = draw_teacher(data, config, rng, model.cost_scale)
            replay_batch = draw_replay(data, buffer, config, rng, model.cost_scale) if buffer is not None else None
            for _ in range(f["critic_updates_per_step"]):
                count = min(c["points_per_batch"], model.problem.n_elements - 1)
                positions = torch.as_tensor(rng.choice(model.problem.n_elements - 1, count, replace=False), device=device)
                ct = critic_terms(model, plant, batch, terminal, positions)
                if replay_batch is not None and f["physics_on_replay_weight"] > 0:
                    extra = critic_terms(model, plant, *replay_batch)
                    for name in ("adjoint_loss", "terminal_loss", "boundary_loss"):
                        weight = f["physics_on_replay_weight"]
                        ct[name] = (ct[name] + weight * extra[name]) / (1 + weight)
                cl = critic_loss(ct, config)
                optimize(cl, critic, critic_parameters, settings["gradient_clip"])
            u_count = min(settings["points_per_batch"], model.problem.n_elements)
            u_positions = torch.as_tensor(rng.choice(model.problem.n_elements, u_count, replace=False), device=device)
            # Reuse the teacher's case selection and preserve the critic's
            # original times. Only actor control supervision gets new times.
            teacher_steps = batch["steps"].detach().cpu().numpy()
            teacher_cases = batch["case_indices"]
            n_dagger = (int(round(len(teacher_cases)*config["dagger"]["fraction"])) if labels else 0)
            if n_dagger >= len(teacher_cases):
                raise ValueError("The mixed batch must retain original teacher profiles.")
            if n_dagger:
                keep = np.sort(dagger_rng.choice(len(teacher_cases), len(teacher_cases)-n_dagger, replace=False))
                teacher_cases, teacher_steps = teacher_cases[keep], teacher_steps[keep]
            actor_steps = sampler.sample(teacher_cases, teacher_steps, epoch)
            supervision = (data.snapshots(teacher_cases, actor_steps, model.cost_scale)
                           if sampler.active(epoch) else None)
            if n_dagger:
                if supervision is None:
                    supervision = data.snapshots(teacher_cases, actor_steps, model.cost_scale)
                supervision = labels.mixed_batch(supervision, n_dagger, dagger_rng, model.cost_scale)
                dagger_profiles += n_dagger
            at = policy_terms(model, plant, batch, positions=u_positions, supervision_batch=supervision,
                              control_observer=lambda mse: sampler.update(teacher_cases, actor_steps, mse[:len(teacher_cases)]))
            if replay_batch is not None and f["physics_on_replay_weight"] > 0:
                extra = policy_terms(model, plant, replay_batch[0], supervised=False)
                weight = f["physics_on_replay_weight"]
                at["optimality_loss"] = (at["optimality_loss"] + weight * extra["optimality_loss"]) / (1 + weight)
            needs_replay = factor > 0 and (global_step - 1) % f["replay_every_steps"] == 0
            needs_replay &= (l["state_weight"] + l["cost_weight"] + l["cost_gap_weight"] > 0 or f["physics_on_replay_weight"] > 0)
            if needs_replay:
                selection = rng.choice(data.data["train_indices"], size=min(l["rollout_batch_size"], len(data.data["train_indices"])), replace=False)
                initial_state, reference, teachers, teacher_u, windows = data.trajectory(selection, model.cost_scale)
                k0 = 0 if f["replay_start"] == "initial" else int(np.floor(rng.random() ** settings["time_sampling_power"] * model.problem.n_steps))
                controls, states = plant.rollout(model.control, teachers[:, k0], windows, k0)
                costs = plant.costs(controls, states, reference, k0)
                with torch.no_grad():
                    teacher_costs = plant.costs(teacher_u[:, k0:], teachers[:, k0:], reference, k0)
                at["state_loss"] = plant.state_errors(states, teachers, k0).mean() / model.cost_scale
                at["cost_loss"] = costs.mean() / model.cost_scale
                at["cost_gap_loss"] = ((costs - teacher_costs) / model.cost_scale).square().mean()
                costates = (plant.reconstruct_replay_costate(states.detach(), reference[:, k0:])
                            if f["replay_adjoint"] == "reconstructed" else None)
                buffer = (selection.copy(), k0, states.detach(), costates)
                replay_updates += 1
            if hamiltonian is not None:
                value_started = time.perf_counter()
                at.update(hamiltonian.terms(model, batch))
                value_profile['query_seconds'] += time.perf_counter()-value_started
                value_profile['query_calls'] += 1
            al = actor_loss(at, config, factor)
            # A pure-replay objective has no gradient on skipped replay steps.
            active_actor_weight = (config["hamiltonian"]["alpha"] + config["hamiltonian"]["beta"] + l["control_weight"] + factor * c["optimality_weight"] +
                (factor * (l["state_weight"] + l["cost_weight"] + l["cost_gap_weight"]) if needs_replay else 0.))
            if active_actor_weight > 0 and al.requires_grad:
                optimize(al, actor, actor_parameters, settings["gradient_clip"])
            for name in TERMS:
                aggregate[name] += float((ct[name] + at[name]).detach())
            aggregate["actor_loss"] += float(al.detach())
            aggregate["critic_loss"] += float(cl.detach())
        for scheduler in schedulers:
            scheduler.step()
        row = {"epoch": epoch, "physical_weight_factor": factor, "replay_updates": replay_updates,
               "learning_rate": actor.param_groups[0]["lr"],
               **{name: value / settings["steps_per_epoch"] for name, value in aggregate.items()}}
        history.append(row)
        if epoch % settings["validate_every"] == 0 or epoch == settings["epochs"]:
            validation_rows = [] if record_replay_history else None
            validation = assess(model, plant, data, data.data["validation_indices"], validation_rows)
            if record_replay_history:
                record_costs(epoch, 'validation', [{k:r[k] for k in ('case_index','cost','teacher_cost')} for r in validation_rows])
                record_costs(epoch, 'train', replay_cost_rows(model, plant, data, data.data['train_indices']))
            validation_history.append({"epoch": epoch, **validation})
            if validation[criterion] < best:
                best, best_epoch = validation[criterion], epoch
                save_checkpoint(model, checkpoint, epoch, validation)
                if hamiltonian is not None:
                    hamiltonian.save_selected(checkpoint, epoch, epoch)
            write_json(directory / "progress.json", dict(epoch=epoch, actor_updates=global_step, best_epoch=best_epoch, best_cost=best, validation_cost=validation["mean_cost"], elapsed_seconds=time.perf_counter()-started))
            print(f"Epoch {epoch}/{settings['epochs']} u_loss={row['actor_loss']:.5g} P_loss={row['critic_loss']:.5g} "
                  f"validation_J={validation['mean_cost']:.6g} teacher_J={validation['mean_teacher_cost']:.6g} "
                  f"gap={validation['relative_mean_cost_gap']} best={best_epoch}", flush=True)
            if settings["patience"] > 0 and epoch - best_epoch >= settings["patience"]:
                break
        elif epoch % settings["log_every"] == 0:
            print(f"Epoch {epoch}/{settings['epochs']} u_loss={row['actor_loss']:.5g} P_loss={row['critic_loss']:.5g}", flush=True)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    memory = dict(cpu_process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,
                  cuda_training_peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
                  cuda_training_peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20 if device.type=='cuda' else None)
    last_metrics = assess(model, plant, data, data.data["validation_indices"])
    save_checkpoint(model, directory / "mionet_last.pt", epoch, last_metrics)
    operator = load_operator(checkpoint, str(device))
    rows, partitions = {}, {}
    for name in ("train", "validation", "test"):
        rows[name] = []
        partitions[name] = assess(operator.model, operator.plant, data, data.data[name + "_indices"], rows[name])
    summary = dict(best_epoch=best_epoch, epochs_run=epoch, training_seconds=seconds, device=str(device),
                   parameter_count=sum(v.numel() for v in model.parameters()),
                   control_parameter_count=sum(v.numel() for v in actor_parameters),
                   costate_parameter_count=sum(v.numel() for v in critic_parameters),
                   selection_metric=settings["selection_metric"], best_selection_score=best,
                   initial_validation=initial, **partitions, feedback=True,
                   fourier_features=config["model"]["fourier_features"], loss_config=l, costate_config=c,
                   feedback_config=f, normalization={"cost_scale": float(model.cost_scale),
                   "control_scale": float(model.control.output_scale), "costate_scale": float(model.costate.output_scale)},
                   dataset_signature=str(data.data["signature"]), supervision=config["dataset"]["teacher"],
                   costate_definition="M P_k = gradient of relative-discount J_k; lambda_k = gamma^k M P_k for original J_0",
                   costate_error_evaluation="Teacher states; adjoint/terminal/optimality residuals use closed-loop replay states",
                   boundary_enforcement={"state": "exact homogeneous Dirichlet in FEM", "costate_hard": config["mionet"]["hard_costate_boundary"]})
    if initial_checkpoint and checkpoint_sha(initial_checkpoint) != initial_sha:
        raise ValueError("Fine-tuning source checkpoint was overwritten.")
    summary["replay_cost_monitoring"] = dict(enabled=record_replay_history, train_cases=len(data.data["train_indices"]), validation_cases=len(data.data["validation_indices"]), cadence=settings["validate_every"])
    summary["resources"] = memory
    summary["hamiltonian"] = dict(config=config["hamiltonian"], reference_sha=initial_sha, critic_history=hamiltonian.logs if hamiltonian else [], profile=value_profile)
    summary["fine_tuning"] = dict(initial_checkpoint=str(initial_checkpoint) if initial_checkpoint else None,
                                  initial_checkpoint_sha=initial_sha,
                                  optimizer="Fresh Adam for both comparison arms; checkpoint normalizations retained",
                                  dagger_profiles=dagger_profiles,
                                  dagger_labels=len(labels.records) if labels else 0,
                                  actor_updates=epoch*settings["steps_per_epoch"])
    write_json(directory / "per_case_metrics.json", rows)
    summary["control_sampling"] = sampler.save(directory)
    write_json(directory / "training_summary.json", summary)
    for filename, values in (("loss_history.csv", history), ("validation_history.csv", validation_history)):
        with (directory / filename).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    print(f"Saved best checkpoint at epoch {best_epoch}; test J={partitions['test']['mean_cost']:.6g}", flush=True)
    return operator, summary


def evaluate_operator(operator, config, directory, dataset_path=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if config["sensors"] != operator.config["sensors"]:
        raise ValueError("Use the sensor grids stored in the checkpoint.")
    problem = evaluation_problem(config)
    result = operator.rollout(problem)
    save_results(result, directory / "example_mionet", plots=config["evaluation"]["plots"])
    ref = operator.model.cost_scale
    cast = lambda a: torch.as_tensor(a, device=ref.device, dtype=ref.dtype)
    windows = cast(reference_windows(problem, config["sensors"]))[None]
    with torch.no_grad():
        costate = field_trajectory(operator.model, operator.plant, operator.model.costate,
                                  cast(result["X"])[None], windows, config["training"]["prediction_chunk"])[0].cpu().numpy()
    save_npz(directory / "example_costate.npz", t=result["t"], P=costate,
             x=operator.plant.x_state.cpu().numpy(), definition="M P_k = gradient of relative-discount J_k")
    output = dict(example_cost=result["J"], feedback=True, example_inference_seconds=result["inference_seconds"],
                  max_dynamics_residual=result["max_dynamics_residual"], checkpoint_selection=operator.checkpoint_info)
    if config["evaluation"]["compare_ipopt"]:
        target = solve_magnetic_ipopt(problem)
        save_results(target, directory / "example_ipopt", plots=config["evaluation"]["plots"])
        gap = result["J"] - target["J"]
        output["example_comparison"] = dict(reference_method="ipopt", operator_cost=result["J"], reference_cost=target["J"],
            absolute_cost_gap=gap, relative_cost_gap=gap / abs(target["J"]) if abs(target["J"]) > 1e-12 else None,
            control_rmse=float(np.sqrt(np.mean((result["U"] - target["U"]) ** 2))),
            state_rmse=float(np.sqrt(np.mean((result["X"] - target["X"]) ** 2))))
    if dataset_path is not None and Path(dataset_path).exists():
        data = FeedbackData(dataset_path, operator.config, operator.plant.numerical)
        if str(data.data["signature"]) != operator.checkpoint_info["dataset_signature"]:
            raise ValueError("This dataset does not belong to the checkpoint.")
        for name in ("train", "validation", "test"):
            output[name] = assess(operator.model, operator.plant, data, data.data[name + "_indices"])
        output["test_rollouts"] = []
        for index in data.data["test_indices"][:config["evaluation"]["test_rollouts"]]:
            index = int(index)
            replay = operator.rollout(data.cases[index])
            teacher_cost = float(data.data["J"][index])
            gap = replay["J"] - teacher_cost
            target_u = data.data["U"][index].reshape(replay["U"].shape)
            output["test_rollouts"].append(dict(case_index=index, feedback=True, operator_cost=replay["J"],
                reference_cost=teacher_cost, absolute_cost_gap=gap,
                relative_cost_gap=gap / abs(teacher_cost) if abs(teacher_cost) > config["loss"]["scale_floor"] else None,
                control_rmse=float(np.sqrt(np.mean((replay["U"] - target_u) ** 2))),
                state_rmse=float(np.sqrt(np.mean((replay["X"] - data.data["X"][index]) ** 2))),
                max_dynamics_residual=replay["max_dynamics_residual"]))
    write_json(directory / "evaluation_summary.json", output)
    print(json.dumps(output, indent=2, allow_nan=False), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--mode", choices=("generate", "train", "evaluate", "all"), default="all")
    parser.add_argument("--out", type=Path, default=Path("results_mionet"))
    parser.add_argument("--dataset", type=Path, help="Reuse an existing ORIGINAL DeepONet dataset.npz; also works with all.")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--initial-checkpoint", type=Path, help="Frozen reference and initial weights for one refinement round.")
    parser.add_argument("--device", help="auto, cpu, cuda or cuda:0")
    parser.add_argument("--write-default-config", type=Path)
    args = parser.parse_args()
    if args.write_default_config:
        write_json(args.write_default_config, default_mionet_config())
        return
    if args.checkpoint and args.mode != "evaluate":
        parser.error("--checkpoint is only supported with evaluate.")
    if args.dataset and args.mode == "generate":
        parser.error("--dataset selects an existing dataset; use train, evaluate or all.")
    dataset_path = args.dataset or args.out / "dataset.npz"
    if args.mode == "evaluate":
        operator = load_operator(args.checkpoint or args.out / "mionet.pt", args.device or "auto")
        config = load_mionet_config(args.config) if args.config else operator.config
        evaluate_operator(operator, config, args.out / "evaluation", dataset_path)
        return
    config = load_mionet_config(args.config)
    if args.device:
        config["training"]["device"] = args.device
        config = resolve_mionet_config(config)
    if args.mode in ("generate", "all") and args.dataset is None:
        dataset_path = generate_dataset(base_config(config), args.out)
    if args.mode in ("train", "all"):
        if not dataset_path.exists():
            parser.error("Dataset not found. Use generate or all first, or pass --dataset.")
        operator, _ = train_operator(config, dataset_path, args.out, initial_checkpoint=args.initial_checkpoint)
        if args.mode == "all":
            evaluate_operator(operator, config, args.out / "evaluation", dataset_path)


if __name__ == "__main__":
    main()
