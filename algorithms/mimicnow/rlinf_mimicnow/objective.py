# Copyright 2027 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RLinf actor update adapted from MimicNow actor_graph.py (Apache-2.0).

Keep the native capture and replay lifecycle. Compute the survival-weighted
objective in the Hub so autograd traverses the actual imagined trajectory.
"""

import torch
from mimicnow import fp8
from mimicnow.actor_graph import ActorGraph
from mimicnow.adjoint_clip import clip_adjoint
from mimicnow.mdp import normalize_xi, unflatten_state
from mimicnow.survival import cumulative_survival

from . import checked_loss, imagined_return


def flatten(sequence):
    return torch.stack(sequence).flatten(0, 1)


class RegisteredActor(ActorGraph):
    @classmethod
    def from_graph(cls, graph):
        return cls(
            graph.pi,
            graph.critic,
            graph.mdp,
            graph.motion,
            graph.imag_step,
            graph.reward_term,
            graph.critic_input,
            graph.H,
            graph.K,
            graph.gamma,
            graph.adjoint_clip,
            graph.clearance,
        )

    def _rollout(self, s, h):
        fp8.prepare()
        fp8.prepare(self.pi)
        initial = state = unflatten_state(s["s"])
        xi, frame, previous = s["xi"], s["f"], s["a_prev"]
        normalized = normalize_xi(xi)
        with torch.no_grad():
            history = self.mdp.obs(
                unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"]
            )
        history = self.mdp.add_noise(history)
        start_goal = goal = self.motion.goal(frame, self.K)
        states, frames, goals, actions, prior = [], [], [], [], []
        for step in range(self.H):
            if step:
                *parts, history, previous = clip_adjoint(
                    self.adjoint_clip, *state, history, previous
                )
                state = tuple(parts)
            prior.append(previous)
            state, previous, history, frame, goal = self.imag_step(
                state, history, previous, frame, xi, normalized, goal
            )
            actions.append(previous)
            states.append(state)
            goals.append(goal)
            frames.append(frame)
        batch = tuple(flatten(component) for component in zip(*states, strict=True))
        indices = flatten(frames)
        reward, done = self.reward_term(
            batch, indices, flatten(actions), flatten(prior)
        )
        reward = reward.view(self.H, -1)
        done = done.view_as(reward)
        costs = self.clearance.cost(batch, indices).view_as(reward)
        value = self.critic.actor_value(
            self.critic_input(state, frame, normalized, goal)
        )
        survival = cumulative_survival(1 - done)
        returns, weights = imagined_return(reward - costs, survival, value, self.gamma)
        loss, stats = checked_loss()(imagined_returns=returns)
        self.pi.zero_grad(set_to_none=False)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.pi.parameters(), 1.0)
        torch.nn.utils.clip_grad_value_(self.pi.parameters(), 0.1)
        return {
            "loss": stats["actor_loss"],
            "gn": norm.detach(),
            "S0": initial,
            "Ss": states,
            "Fs": frames,
            "Gs": goals,
            "xi_n": normalized,
            "g0": start_goal,
            "rews": reward.detach(),
            "dones": done.detach(),
            "r_sum": (weights.detach() * reward.detach()).sum(0),
            "c": survival[-1].detach(),
        }
