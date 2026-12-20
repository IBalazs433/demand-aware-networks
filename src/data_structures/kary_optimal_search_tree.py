"""
Class representing a k-ary optimal search tree.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from math import inf

from .kary_search_tree import KArySearchTree, SplitChoice, TreeChoices


DPCost = list[list[list[float]]]


class KAryOptimalSearchTree(KArySearchTree):
    """
    Class representing a k-ary optimal search tree.

    The tree minimizes the total search cost for the given access sequence.
    After initialization, all keys are inserted using the computed fixed
    dynamic-programming choices.

    Parameters
    ----------
    node_keys : Iterable[int]
        Unique keys to store in the tree.
    access_seq : Iterable[int]
        Accesses whose frequencies determine the optimum.
    k : int, default=3
        The maximum number of children per node.

    Attributes
    ----------
    root : KAryNode | None
        The root node of the optimal k-ary tree.
    total_search_cost : int
        Cumulative number of nodes visited during all searches.
    cumulative_search_costs : list[int]
        Cumulative search costs after each search.
    frequencies : Counter[int]
        The frequencies of each key in the access sequence.
    dp_cost : DPCost
        Minimum cost for each interval and number of forest roots.
    tree_choice : TreeChoices
        Root and forest choices for each interval.
    split_choice : SplitChoice
        Split points used to reconstruct forests with multiple roots.

    Methods
    -------
    _optimal_kary_tree_dp(frequencies, k)
        Compute dynamic-programming costs and reconstruction choices.
    _forest_cost(costs, start, end, count, k)
        Return the cost of a forest interval.
    """

    def __init__(
        self,
        node_keys: Iterable[int],
        access_seq: Iterable[int],
        k: int = 3,
    ) -> None:
        """
        Initialize a new optimal k-ary search tree.
        """
        node_keys_list: list[int] = sorted(list(node_keys))
        access_seq_list: list[int] = list(access_seq)

        if k < 1:
            raise ValueError("k must be at least 1")

        self.frequencies: Counter[int] = Counter(access_seq_list)
        frequencies: list[int] = [
            self.frequencies[key] for key in node_keys_list
        ]

        self.dp_cost, self.tree_choice, self.split_choice = (
            self._optimal_kary_tree_dp(frequencies, k)
        )

        super().__init__(
            node_keys_list,
            access_seq=access_seq_list,
            k=k,
            insertion_strategy="fixed",
            tree_choice=self.tree_choice,
            split_choice=self.split_choice,
        )

    @classmethod
    def _optimal_kary_tree_dp(
        cls,
        frequencies: list[int],
        k: int,
    ) -> tuple[
        DPCost,
        TreeChoices,
        SplitChoice,
    ]:
        """
        Compute minimum costs and reconstruction choices by dynamic programming.

        Parameters
        ----------
        frequencies : list[int]
            The frequency of each key.
        k : int
            The maximum number of children per node.

        Returns
        -------
        costs : DPCost
            Minimum costs for each interval and forest count.
        tree_choice : TreeChoices
            Root and forest choices for each interval.
        split_choice : SplitChoice
            Split points for forests with multiple roots.
        """
        # Compute prefix sums of frequencies for efficient interval weight calculation.
        size = len(frequencies)
        prefix_sums = [0] * (size + 1)
        for index, frequency in enumerate(frequencies):
            prefix_sums[index + 1] = prefix_sums[index] + frequency

        # Initialize the cost, tree choice, and split choice matrices for dynamic programming.
        costs: DPCost = [
            [[inf] * (k + 1) for _ in range(size)]
            for _ in range(size)
        ]
        tree_choice: TreeChoices = [
            [None] * size for _ in range(size)
        ]
        split_choice: SplitChoice = [
            [[None] * (k + 1) for _ in range(size)]
            for _ in range(size)
        ]

        # Fill the cost, tree choice, and split choice matrices using dynamic programming.
        # Consider all possible roots and forest counts for the current interval and choose 
        for interval_size in range(1, size + 1):
            for start in range(size - interval_size + 1):
                end = start + interval_size - 1
                weight = prefix_sums[end + 1] - prefix_sums[start]
                best_cost = inf

                for root in range(start, end + 1):
                    for left_count in range(k + 1):
                        left_cost = cls._forest_cost(
                            costs, start, root - 1, left_count, k
                        )
                        for right_count in range(k + 1 - left_count):
                            right_cost = cls._forest_cost(
                                costs, root + 1, end, right_count, k
                            )
                            cost = left_cost + right_cost + weight
                            if cost < best_cost:
                                best_cost = cost
                                tree_choice[start][end] = (
                                    root, left_count, right_count
                                )

                costs[start][end][1] = best_cost

                for count in range(2, k + 1):
                    best_cost = inf
                    for split in range(start, end):
                        cost = (
                            costs[start][split][1]
                            + cls._forest_cost(costs, split + 1, end, count - 1, k)
                        )
                        if cost < best_cost:
                            best_cost = cost
                            split_choice[start][end][count] = split
                    costs[start][end][count] = best_cost

        return costs, tree_choice, split_choice

    @staticmethod
    def _forest_cost(
        costs: DPCost,
        start: int,
        end: int,
        count: int,
        k: int,
    ) -> float:
        """
        Return the cost of a forest interval, or infinity if it is impossible.

        Parameters
        ----------
        costs : DPCost
            Minimum costs for intervals and forest counts.
        start : int
            The starting index of the interval.
        end : int
            The ending index of the interval.
        count : int
            The number of roots in the forest.
        k : int
            The maximum number of roots allowed in the forest.

        Returns
        -------
        float
            The minimum cost for the specified interval and forest count.
        """
        if start > end:
            return 0 if count == 0 else inf
        if not 1 <= count <= k:
            return inf
        return costs[start][end][count]
    