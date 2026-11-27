"""Budget-matched model-free TD3 ablations on the periodic pendulum."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pendulum_td3 import Pendulum, SOURCE, observe, train, wrap
from td3_study import write_csv

VARIANTS = {
    "baseline": {},
    "curriculum": {"curriculum": True},
    "mirror": {"mirror": .5},
    "hold01": {"hold_seconds": .1},
    "hold03": {"hold_seconds": .3},
    "decay": {"noise_end": .3},
    "rates": {"td3": {"actor_lr": 1e-4, "critic_lr": 3e-4}},
    "delay4": {"td3": {"policy_delay": 4}},
    "smooth01": {"td3": {"policy_noise": .1}},
    "smooth02": {"td3": {"policy_noise": .2}},
    "odd": {"td3": {"centered_actor": False, "odd_actor": True}},
    "tau_fast": {"td3": {"tau": .005}},
}


class Diagnostics:
    def __init__(self):
        self.update = {}
        self.blocks = []
        self.validation = []
        self.values = []
        self.coverage = []

    def visit(self, reward, torque, plant, offset):
        if offset == 0:
            self.blocks.append(dict(cost=0., saturation_count=0, length=0))
        block = self.blocks[-1]
        block["cost"] -= plant.gamma**offset * reward
        block["saturation_count"] += abs(torque) >= .99*plant.u_max
        block["length"] += 1

    @torch.inference_mode()
    def validate(self, dest, plant, agent, replay, initials, xs, us, step):
        errors = wrap(xs[:, :, 0])
        tail = min(plant.steps+1, round(1./plant.dt)+1)
        success = ((abs(errors[:, -tail:]) < .1) &
                   (abs(xs[:, -tail:, 1]) < .2)).all(axis=1)
        costs = sum(plant.costs(xs, us))
        fractions = (abs(us) >= .99*plant.u_max).mean(axis=1)
        for i, (x, cost) in enumerate(zip(initials, costs)):
            self.validation.append(dict(transitions=step, case=i+1, theta0=x[0], omega0=x[1],
                                        cost=cost, reflected_cost=costs[i ^ 1], success=int(success[i]),
                                        final_error=errors[i, -1], final_omega=xs[i, -1, 1],
                                        near_limit=fractions[i]))
        # Output of the pre-tanh transformation at every visited validation state.
        sample = torch.as_tensor(observe(*np.moveaxis(xs[:, :-1], -1, 0))
                                 .reshape(-1, 3), device=agent.device)
        actor = agent.actor
        logits = actor.logits(sample)
        if actor.odd_actor:
            logits = (logits-actor.logits(sample*actor.reflection_sign))/2
        else:
            logits = logits-actor.logits(torch.zeros_like(sample[:1]))
        logit_abs = logits.abs().cpu().numpy()

        # Compare Q(s,pi(s)) to the realized return and to an explicitly
        # bootstrapped version since the policy's task is continuing.
        indices = [0, 1, 4, 5, 12, 13]
        start_obs = torch.as_tensor(observe(*xs[indices, 0].T), device=agent.device)
        end_obs = torch.as_tensor(observe(*xs[indices, -1].T), device=agent.device)
        acts = actor(start_obs)
        q1 = agent.critic1(start_obs, acts).cpu().numpy().ravel()
        q2 = agent.critic2(start_obs, acts).cpu().numpy().ravel()
        end_action = agent.actor_target(end_obs)
        tail_q = torch.minimum(agent.critic1_target(end_obs, end_action),
                               agent.critic2_target(end_obs, end_action)).cpu().numpy().ravel()
        for j, i in enumerate(indices):
            self.values.append(dict(transitions=step, case=i+1, q1=q1[j], q2=q2[j],
                                    return_10s=-costs[i], tail_q=tail_q[j],
                                    bootstrapped_return=-costs[i]+plant.gamma**plant.steps*tail_q[j]))

        theta = abs(np.arctan2(replay.estados[:len(replay), 0], replay.estados[:len(replay), 1]+1))
        omega = abs(replay.estados[:len(replay), 2])
        hist, a_edges, v_edges = np.histogram2d(theta, omega, bins=[
            [0, .1, .25, .5, 1., 2., np.pi+1e-6], [0, .2, .5, 1., 2., 4., np.inf]])
        self.coverage.extend(dict(transitions=step, angle_lo=a_edges[i], angle_hi=a_edges[i+1],
                                  speed_lo=v_edges[j], speed_hi=v_edges[j+1], count=int(hist[i, j]))
                             for i,j in np.ndindex(hist.shape))
        for name, rows in (("validation_cases", self.validation), ("returns", self.values),
                           ("replay_coverage", self.coverage), ("collection_blocks", self.blocks)):
            write_csv(dest/f"{name}.csv", rows)
        return dict(stabilization=success.mean(), near_limit=fractions.mean(),
                    mean_final_error=abs(errors[:, -1]).mean(), mean_final_omega=abs(xs[:, -1, 1]).mean(),
                    mirror_gap=float(np.abs(costs[::2]-costs[1::2]).mean()),
                    worst_case=int(np.argmax(costs)+1), worst_cost=float(max(costs)),
                    logit_mean=float(logit_abs.mean()), logit_p95=float(np.percentile(logit_abs, 95)),
                    logit_max=float(logit_abs.max()), replay_near=float(np.mean((theta < .1) & (omega < .2))),
                    **{key: value for key, value in self.update.items() if not key.startswith("replay_bin_")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--budget", type=int, default=100000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = json.loads(SOURCE.read_text())
    train(args.output, args.device, args.seed, Pendulum(), source, args.budget,
          VARIANTS[args.variant], Diagnostics())


if __name__ == "__main__":
    main()
