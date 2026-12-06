# SPDX-License-Identifier: AGPL-3.0-or-later

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from stats import (
    changed_selection_rate,
    contribution_shares,
    mean_jaccard,
    routing_divergence,
    selection_frequency,
    split_half_divergence,
)


class StatsTests(unittest.TestCase):
    def test_selection_frequency(self) -> None:
        indices = torch.tensor([[0, 1], [0, 2], [0, 3], [1, 2]])

        frequency = selection_frequency(indices, expert_count=5)

        self.assertEqual(frequency.tolist(), [0.75, 0.5, 0.5, 0.25, 0.0])

    def test_routing_divergence_extremes(self) -> None:
        a = selection_frequency(torch.tensor([[0, 1], [0, 1]]), 4)
        b = selection_frequency(torch.tensor([[2, 3], [2, 3]]), 4)

        self.assertAlmostEqual(routing_divergence(a, a), 0.0)
        self.assertAlmostEqual(routing_divergence(a, b), 1.0)

    def test_split_half_divergence_of_identical_prompts_is_zero(self) -> None:
        indices = torch.tensor([[0, 1]] * 10)
        generator = torch.Generator().manual_seed(0)

        self.assertAlmostEqual(split_half_divergence(indices, 4, generator), 0.0)

    def test_mean_jaccard(self) -> None:
        a = torch.tensor([[0, 1], [0, 1]])
        b = torch.tensor([[0, 2], [0, 2]])

        # Identical sets within a group; one of three experts shared between groups.
        self.assertAlmostEqual(mean_jaccard(a, a, 4), 1.0)
        self.assertAlmostEqual(mean_jaccard(a, b, 4), 1 / 3)

    def test_changed_selection_rate(self) -> None:
        # Expert 0 reads the first component, experts 1 and 2 the second.
        weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.5]])
        inputs = torch.tensor([[5.0, 1.0]])

        # Removing the first component makes expert 0 lose its only signal,
        # so the single selection moves from expert 0 to expert 1.
        self.assertAlmostEqual(
            changed_selection_rate(inputs, weight, torch.tensor([1.0, 0.0]), 1), 1.0
        )
        # Removing a component that the selected expert does not read changes nothing.
        self.assertAlmostEqual(
            changed_selection_rate(inputs, weight, torch.tensor([0.0, 1.0]), 1), 0.0
        )

    def test_contribution_shares_add_up(self) -> None:
        torch.manual_seed(0)
        routed_good, routed_bad = torch.randn(6, 8), torch.randn(6, 8) + 1.0
        shared_good, shared_bad = torch.randn(6, 8), torch.randn(6, 8) - 0.3

        shares = contribution_shares(
            routed_good,
            routed_bad,
            shared_good,
            shared_bad,
            routed_good + shared_good,
            routed_bad + shared_bad,
        )

        self.assertAlmostEqual(
            shares["routed_share"] + shares["shared_share"], 1.0, places=5
        )
        self.assertGreater(shares["routed_share"], shares["shared_share"])


if __name__ == "__main__":
    unittest.main()
