"""Critic context sensitivity and rankings for one action followed by a frozen policy."""
import argparse
import copy
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch

from ddpg_fun import Critico
from reselect_td3 import batch_rollout
from td3_optimality import OUT, SOURCE
from td3_study import ControlledVanDerPol, load, metrics, write_csv

STATES = np.array([[0., 0.], [.01, -.01], [-.07, .03], [1., 0.], [-1.6, 1.3], [.6, -1.7]],
                  dtype=np.float32)
STEPS = (.001, .01, .05)


def qnet(checkpoint, name):
    critic = Critico(2, 1)
    if checkpoint["config"].get("fixed_critic_scales", False):
        critic.use_fixed_input_scales()
    critic.load_state_dict(checkpoint[name])
    return critic.eval()


def q_grad(critic, x, u):
    a = torch.as_tensor(u, dtype=torch.float32).reshape(-1, 1).requires_grad_(True)
    q = critic(torch.as_tensor(x, dtype=torch.float32), a)
    grad, = torch.autograd.grad(q[0, 0], a)
    return q[0, 0].item(), grad[0, 0].item()


def contexts(critics, actor):
    rng = np.random.default_rng(19220)
    for case in (1, 4):
        state = STATES[case]
        with torch.no_grad():
            action = actor(torch.tensor(state[None])).item()
        for mode in ("train", "eval"):
            for name, network in critics.items():
                critic = copy.deepcopy(network).train(mode == "train")
                for context in range(12):
                    spread = (.04, .2, 2.)[context % 3]
                    center = np.array([1.1, -.7]) if context % 2 else np.zeros(2)
                    x = rng.uniform(-spread, spread, (64, 2)) + center
                    u = rng.uniform(-4, 4, 64)
                    x[0], u[0] = state, action
                    q, grad = q_grad(critic, x, u)
                    yield dict(case=case, x1=state[0], x2=state[1], action=action, mode=mode,
                               context=context, critic=name, q=q, dq_du=grad)


def action_rollouts(actor, meta, state, actions):
    env = ControlledVanDerPol(dt=meta["dt"], mu=meta["mu"])
    init = []
    for u in actions:
        env.resetar(state)
        init.append(env.passo(u)[0])
    x, u = batch_rollout(actor, meta, init, 80 - meta["dt"])
    return np.concatenate((np.tile(state, (1,len(actions),1)), x)), np.vstack((actions, u))


def diagnose(path, out):
    torch.manual_seed(0)
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    actor, meta, _ = load(path)
    critics = {name:qnet(checkpoint, name) for name in ("critico","critic2","critico_alvo","critic2_target")}
    out.mkdir(parents=True, exist_ok=True)
    ctx = list(contexts(critics, actor))
    write_csv(out / "batch_contexts.csv", ctx)
    spread = []
    for case, mode, name in sorted({(r["case"],r["mode"],r["critic"]) for r in ctx}):
        rows = [r for r in ctx if (r["case"],r["mode"],r["critic"]) == (case,mode,name)]
        spread.append(dict(case=case, mode=mode, critic=name, q_span=np.ptp([r["q"] for r in rows]),
                           grad_span=np.ptp([r["dq_du"] for r in rows]),
                           negative_grad=sum(r["dq_du"] < 0 for r in rows),
                           positive_grad=sum(r["dq_du"] > 0 for r in rows)))
    write_csv(out / "batch_sensitivity.csv", spread)
    values, rank, signs = [], [], []
    for case, x in enumerate(STATES):
        with torch.no_grad():
            policy_action = actor(torch.tensor(x[None])).item()
        grid = np.unique(np.r_[np.linspace(-4, 4, 17), policy_action].astype(np.float32))
        offsets = [np.clip(policy_action + direction*h, -4, 4) for h in STEPS for direction in (-1,1)]
        actions = np.unique(np.r_[grid, offsets].astype(np.float32))
        trace = action_rollouts(actor, meta, x, actions)
        x_batch = np.tile(x, (len(actions),1))
        with torch.no_grad():
            q = {k: net(torch.from_numpy(x_batch), torch.from_numpy(actions[:,None])).numpy().ravel()
                 for k,net in critics.items() if k in ("critico","critic2")}
        q["min_target"] = np.minimum(*[net(torch.from_numpy(x_batch),torch.from_numpy(actions[:,None])).detach().numpy().ravel()
                                    for k,net in critics.items() if k.endswith(("alvo","target"))])
        for seconds in (20,80):
            rows = metrics(trace, meta, x_batch, seconds)
            costs = np.array([r["cost"] for r in rows])
            finite = np.isfinite(costs)
            idx = np.searchsorted(actions, grid)
            best = idx[np.argmin(costs[idx])]
            ai = np.searchsorted(actions, np.float32(policy_action))
            for i, row in enumerate(rows):
                values.append(dict(case=case, action=actions[i], actor_action=policy_action,
                                   grid=int(i in idx), **row, **{k: y[i] for k,y in q.items()}))
            for name, y in q.items():
                selected = idx[y[idx].argmax()]
                reg = costs[selected] - costs[best] if np.isfinite(costs[best]) else None
                rank.append(dict(case=case, seconds=seconds, critic=name,
                                 rho=spearmanr(y[idx][finite[idx]], -costs[idx][finite[idx]]).statistic
                                 if finite[idx].sum() >= 2 else None,
                                 finite_grid=int(finite[idx].sum()), cost_best=costs[best],
                                 chosen_action=actions[selected], best_grid_action=actions[best],
                                 q_regret=reg, actor_regret=costs[ai]-costs[best] if np.isfinite(costs[best]) else None,
                                 actor_tail_rate=rows[ai]["tail_cost_rate"]))
            for name in ("critico","critic2"):
                _, predicted = q_grad(critics[name], x[None], [policy_action])
                for h in STEPS:
                    lo, hi = np.searchsorted(actions, np.clip([policy_action-h,policy_action+h],-4,4).astype(np.float32))
                    if lo == hi or not finite[[lo,hi]].all():
                        continue
                    observed = -(costs[hi]-costs[lo]) / float(actions[hi]-actions[lo])
                    for tolerance in (1e-6, 1e-4):
                        agree = None if min(abs(predicted),abs(observed)) <= tolerance else int(np.sign(predicted)==np.sign(observed))
                        signs.append(dict(case=case, seconds=seconds, critic=name, step=h,
                                          tolerance=tolerance, predicted=predicted, observed=observed,
                                          sign_agrees=agree, one_sided=int(ai in (lo,hi))))
    write_csv(out / "action_grid.csv", values)
    write_csv(out / "ranking.csv", rank)
    write_csv(out / "gradient_sign.csv", signs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=OUT / "diagnostics")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.historical:
        for seed in (10,11,12):
            for kind in ("best","last"):
                diagnose(SOURCE / "full_C" / str(seed) / f"{kind}.pt",
                         args.output / f"historical_{seed}_{kind}")
    elif args.checkpoint:
        diagnose(args.checkpoint, args.output)
    else:
        parser.error("Specify a checkpoint or --historical")


if __name__ == "__main__":
    main()
