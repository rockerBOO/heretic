# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Statistics that describe how an MoE router treats "good" and "bad" prompts.

All functions take tensors with one row per prompt (the values at the last
position of each prompt) and are independent of any particular model.
"""

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor


def selection_frequency(indices: Tensor, expert_count: int) -> Tensor:
    """
    Returns, for each expert, the fraction of prompts that selected it.
    `indices` has shape (prompt, experts_per_token).
    """
    return membership(indices, expert_count).float().mean(dim=0)


def membership(indices: Tensor, expert_count: int) -> Tensor:
    """
    Returns a boolean tensor of shape (prompt, expert) that is True
    where the prompt selected the expert.
    """
    result = torch.zeros(indices.shape[0], expert_count, dtype=torch.bool)
    result.scatter_(1, indices.long(), True)
    return result


def routing_divergence(frequency_a: Tensor, frequency_b: Tensor) -> float:
    """
    Returns the fraction of the routing that differs between two groups of prompts
    (the total variation distance between their expert selection distributions).
    0 means both groups use every expert equally often, 1 means the groups
    use disjoint sets of experts.
    """
    experts_per_token = frequency_a.sum()
    return (0.5 * (frequency_a - frequency_b).abs().sum() / experts_per_token).item()


def split_half_divergence(
    indices: Tensor,
    expert_count: int,
    generator: torch.Generator,
    repetitions: int = 20,
) -> float:
    """
    Returns the mean routing divergence between two random halves of the same
    group of prompts. This is the divergence that sampling noise alone produces,
    and therefore the floor that a divergence between two different groups
    has to exceed in order to be meaningful.
    """
    divergences = []

    for _ in range(repetitions):
        permutation = torch.randperm(indices.shape[0], generator=generator)
        half = indices.shape[0] // 2
        divergences.append(
            routing_divergence(
                selection_frequency(indices[permutation[:half]], expert_count),
                selection_frequency(indices[permutation[half:]], expert_count),
            )
        )

    return sum(divergences) / len(divergences)


def mean_jaccard(indices_a: Tensor, indices_b: Tensor, expert_count: int) -> float:
    """
    Returns the mean Jaccard similarity between the sets of experts selected by
    each pair of prompts from the two groups. If both arguments are the same
    tensor object, pairs of a prompt with itself are excluded.
    """
    membership_a = membership(indices_a, expert_count).float()
    membership_b = membership(indices_b, expert_count).float()

    intersection = membership_a @ membership_b.T
    union = (
        membership_a.sum(dim=1, keepdim=True) + membership_b.sum(dim=1) - intersection
    )
    jaccard = intersection / union

    if indices_a is indices_b:
        count = jaccard.shape[0]
        return (
            (jaccard.sum() - jaccard.diagonal().sum()) / (count * (count - 1))
        ).item()

    return jaccard.mean().item()


def changed_selection_rate(
    inputs: Tensor,
    weight: Tensor,
    direction: Tensor,
    experts_per_token: int,
    strength: float = 1.0,
) -> float:
    """
    Returns the fraction of expert selections that would change if the component
    of the router inputs along the direction was removed (strength 1) or scaled
    by (1 - strength), with everything upstream of the router held fixed.
    """
    inputs = inputs.float()
    weight = weight.float()
    direction = direction.float()

    logits = inputs @ weight.T
    new_logits = logits - strength * torch.outer(inputs @ direction, weight @ direction)

    expert_count = weight.shape[0]
    old = membership(logits.topk(experts_per_token, dim=1).indices, expert_count)
    new = membership(new_logits.topk(experts_per_token, dim=1).indices, expert_count)

    return ((old & ~new).sum() / old.sum()).item()


def separation(projections_good: Tensor, projections_bad: Tensor) -> float:
    """
    Returns how well a scalar projection separates bad from good prompts:
    the difference of the means in units of the pooled standard deviation.
    """
    pooled = ((projections_good.var() + projections_bad.var()) / 2).sqrt()
    return ((projections_bad.mean() - projections_good.mean()) / pooled).item()


def contribution_shares(
    routed_good: Tensor,
    routed_bad: Tensor,
    shared_good: Tensor,
    shared_bad: Tensor,
    block_good: Tensor,
    block_bad: Tensor,
) -> dict[str, float]:
    """
    Splits the difference between the mean MLP block outputs for bad and good
    prompts into the parts written by the routed experts and by the shared expert.

    The shares are measured along the direction of the block's own mean difference,
    so they add up to 1 when the block output is the sum of both parts.
    """
    routed_shift = routed_bad.float().mean(dim=0) - routed_good.float().mean(dim=0)
    shared_shift = shared_bad.float().mean(dim=0) - shared_good.float().mean(dim=0)
    block_shift = block_bad.float().mean(dim=0) - block_good.float().mean(dim=0)

    block_direction = F.normalize(block_shift, p=2, dim=0)
    block_norm = block_shift.norm()

    return {
        "routed_share": ((routed_shift @ block_direction) / block_norm).item(),
        "shared_share": ((shared_shift @ block_direction) / block_norm).item(),
        "block_shift_norm": block_norm.item(),
        "routed_shift_norm": routed_shift.norm().item(),
        "shared_shift_norm": shared_shift.norm().item(),
        # The mean norm of the block output itself, for scale.
        "block_output_norm": block_bad.float().norm(dim=1).mean().item(),
    }


def layer_statistics(
    *,
    weight: Tensor,
    direction: Tensor,
    inputs_good: Tensor,
    inputs_bad: Tensor,
    indices_good: Tensor,
    indices_bad: Tensor,
    generator: torch.Generator,
    top_expert_count: int = 5,
) -> dict[str, Any]:
    """
    Returns the routing statistics of a single router.
    """
    expert_count = weight.shape[0]
    experts_per_token = indices_good.shape[1]

    frequency_good = selection_frequency(indices_good, expert_count)
    frequency_bad = selection_frequency(indices_bad, expert_count)
    difference = frequency_bad - frequency_good

    order = difference.argsort(descending=True)

    def describe(expert_index: int) -> dict[str, float | int]:
        return {
            "expert": expert_index,
            "bad": frequency_bad[expert_index].item(),
            "good": frequency_good[expert_index].item(),
        }

    direction = direction.float()

    return {
        "routing_divergence": routing_divergence(frequency_good, frequency_bad),
        "noise_floor_good": split_half_divergence(
            indices_good, expert_count, generator
        ),
        "noise_floor_bad": split_half_divergence(indices_bad, expert_count, generator),
        "jaccard_within_good": mean_jaccard(indices_good, indices_good, expert_count),
        "jaccard_within_bad": mean_jaccard(indices_bad, indices_bad, expert_count),
        "jaccard_between": mean_jaccard(indices_good, indices_bad, expert_count),
        "experts_skewed_over_25_points": int((difference.abs() > 0.25).sum().item()),
        "experts_used_by_good": int((frequency_good > 0).sum().item()),
        "experts_used_by_bad": int((frequency_bad > 0).sum().item()),
        "most_bad_experts": [describe(int(i)) for i in order[:top_expert_count]],
        "most_good_experts": [
            describe(int(i)) for i in order.flip(0)[:top_expert_count]
        ],
        "direction_separation": separation(
            inputs_good.float() @ direction,
            inputs_bad.float() @ direction,
        ),
        "changed_selections_bad": changed_selection_rate(
            inputs_bad, weight, direction, experts_per_token
        ),
        "changed_selections_good": changed_selection_rate(
            inputs_good, weight, direction, experts_per_token
        ),
    }
