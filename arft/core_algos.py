# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2022 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Core functions to implement PPO algorithms.
The function implemented in this file should be used by trainer with different distributed strategies to
implement PPO-like algorithms.
"""

import torch
import numpy as np
from collections import defaultdict
from collections.abc import Mapping, Sequence

import verl.utils.torch_functional as verl_F

def compute_gae_advantage_return(
    token_level_rewards: torch.Tensor,
    values: torch.Tensor,
    response_mask: torch.Tensor,
    trajectory_uids: np.ndarray,
    step_indices: np.ndarray,
    gamma: torch.Tensor,
    lam: torch.Tensor,
):
    """Adapted from https://github.com/huggingface/trl/blob/main/trl/trainer/ppo_trainer.py

    Args:
        token_level_rewards: `(torch.Tensor)`
            shape is (bs, response_length)
        values: `(torch.Tensor)`
            shape is (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape is (bs, response_length). [EOS] mask. The token after [EOS] have mask zero.
        gamma is `(float)`
            discounted factor used in RL
        lam: `(float)`
            lambda value when computing Generalized Advantage Estimation (https://arxiv.org/abs/1506.02438)

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)

    """
    device = token_level_rewards.device

    with torch.no_grad():
        # Step-level reward: sum of token rewards inside the step.
        rewards = token_level_rewards.sum(dim=1)
        values = values.gather(1, response_mask.sum(1).unsqueeze(1) - 1).squeeze(1)

        # Map trajectories to contiguous ids for compact padding.
        # Use numpy's unique to handle both object and numeric types
        unique_traj_np, traj_inv_np = np.unique(trajectory_uids, return_inverse=True)
        num_traj = len(unique_traj_np)
        traj_inv = torch.as_tensor(traj_inv_np, dtype=torch.long, device=device)
        step_ids = torch.as_tensor(step_indices, device=device)
        max_step = int(step_ids.max().item()) + 1

        # reshape to (num_traj, max_step).
        # Use the same dtype as rewards and values to avoid type mismatch
        rewards_map = torch.zeros((num_traj, max_step), dtype=rewards.dtype, device=device)
        values_map = torch.zeros((num_traj, max_step), dtype=values.dtype, device=device)

        rewards_map[traj_inv, step_ids] = rewards
        values_map[traj_inv, step_ids] = values

        lastgaelam = 0
        advantages_reversed = []

        for t in reversed(range(max_step)):
            nextvalues = values_map[:, t + 1] if t < max_step - 1 else 0.0
            delta = rewards_map[:, t] + gamma * nextvalues - values_map[:, t]
            lastgaelam = delta + gamma * lam * lastgaelam
            advantages_reversed.append(lastgaelam)
        advantages_map = torch.stack(advantages_reversed[::-1], dim=1)

        # Map back to batch rows and then to token level.
        advantages = advantages_map[traj_inv, step_ids]
        returns = advantages + values

        advantages = advantages.unsqueeze(1) * response_mask
        returns = returns.unsqueeze(1) * response_mask
        advantages = verl_F.masked_whiten(advantages, response_mask)

    return advantages, returns

def compute_grpo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    trajectory_uids: np.ndarray,
    agent_stage_ids: np.ndarray | None = None,
    stage_credit_weights: dict | None = None,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute advantage for GRPO, operating only on Outcome reward
    (with only one scalar reward for each response).

    Args:
        token_level_rewards: `(torch.Tensor)`
            shape is (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape is (bs, response_length)
        index: `(np.ndarray)`
            index array for grouping
        epsilon: `(float)`
            small value to avoid division by zero
        norm_adv_by_std_in_grpo: `(bool)`
            whether to scale the GRPO advantage

    Note:
        If norm_adv_by_std_in_grpo is True, the advantage is scaled by the std, as in the original GRPO.
        If False, the advantage is not scaled, as in Dr.GRPO (https://arxiv.org/abs/2503.20783).

    Returns:
        advantages: `(torch.Tensor)`
            shape is (bs, response_length)
        Returns: `(torch.Tensor)`
            shape is (bs, response_length)
    """
    step_scores = token_level_rewards.sum(dim=-1)

    trajectory_scores = {}
    trajectory_group = {}
    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        bsz = step_scores.shape[0]

        # AgentFlow flattens a multi-step trajectory into one row per LLM turn.
        # Outcome GRPO must aggregate every step reward before comparing rollouts;
        # using the first row silently discards the final accuracy reward.
        for i in range(bsz):
            trajectory_uid = trajectory_uids[i]
            group_id = index[i]
            if trajectory_uid in trajectory_group and trajectory_group[trajectory_uid] != group_id:
                raise ValueError(f"trajectory {trajectory_uid!r} spans multiple GRPO groups")
            trajectory_group[trajectory_uid] = group_id
            if trajectory_uid not in trajectory_scores:
                trajectory_scores[trajectory_uid] = step_scores[i].clone()
            else:
                trajectory_scores[trajectory_uid] = trajectory_scores[trajectory_uid] + step_scores[i]

        for trajectory_uid, trajectory_score in trajectory_scores.items():
            id2score[trajectory_group[trajectory_uid]].append(trajectory_score)

        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.zeros_like(id2score[idx][0])
                id2std[idx] = torch.ones_like(id2score[idx][0])
            elif len(id2score[idx]) > 1:
                scores_tensor = torch.stack(id2score[idx])
                id2mean[idx] = torch.mean(scores_tensor)
                id2std[idx] = torch.std(scores_tensor)
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        row_advantages = torch.empty_like(step_scores)
        if agent_stage_ids is not None and len(agent_stage_ids) != bsz:
            raise ValueError("agent_stage_ids must align with flattened AgentFlow rows")

        normalized_stage_weights = {}
        raw_stage_weights = stage_credit_weights or {}
        if isinstance(raw_stage_weights, Mapping):
            stage_weight_items = raw_stage_weights.items()
        elif isinstance(raw_stage_weights, Sequence) and not isinstance(raw_stage_weights, (str, bytes)):
            stage_weight_items = enumerate(raw_stage_weights)
        else:
            raise TypeError(
                "stage_credit_weights must be a mapping or a non-string sequence, "
                f"got {type(raw_stage_weights)!r}"
            )
        for stage, weight in stage_weight_items:
            numeric_weight = float(weight)
            if not np.isfinite(numeric_weight) or numeric_weight < 0.0:
                raise ValueError(f"invalid stage credit weight for stage {stage!r}: {weight!r}")
            normalized_stage_weights[int(stage)] = numeric_weight

        for i in range(bsz):
            trajectory_score = trajectory_scores[trajectory_uids[i]]
            if norm_adv_by_std_in_grpo:
                advantage = (trajectory_score - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
            else:
                advantage = trajectory_score - id2mean[index[i]]
            if agent_stage_ids is not None:
                stage_id = int(agent_stage_ids[i])
                advantage = advantage * normalized_stage_weights.get(stage_id, 1.0)
            row_advantages[i] = advantage
        advantages = row_advantages.unsqueeze(-1) * response_mask

    return advantages, advantages
