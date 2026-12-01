"""
Class representing an Optimal Ternary Search Tree (Optimal TST). 
"""
from collections import Counter

import numpy as np
from .ternary_tree import TernaryTree


class OptimalTernaryTree(TernaryTree):
    """
    A class representing an Optimal Ternary Search Tree (Optimal TST).

    The tree is constructed to minimize the total search cost for the given access sequence.

    Parameters
    ----------
    node_keys : iterable of int
        The keys to be inserted into the Optimal TST.
    access_seq : iterable of int
        The sequence of keys to access after insertion.

    Attributes
    ----------
    root : Node or None
        The root node of the Optimal TST.
    total_search_cost : int
        Cumulative number of nodes visited during all searches.
    cumulative_search_costs : list of int
        Cumulative search costs after each search.
    frequencies : collections.Counter
        The frequencies of each key in the access sequence.
    """

    def __init__(self, node_keys, access_seq):
        """
        Initialize the Optimal Ternary Search Tree.

        Parameters
        ----------
        node_keys : iterable of int
            The keys to be inserted into the Optimal TST.
        access_seq : iterable of int
            The sequence of keys to access after insertion.
        """
        node_keys = sorted(list(node_keys))
        access_seq = list(access_seq)

        self.frequencies = Counter(access_seq)
        frequencies = [self.frequencies[key] for key in node_keys]

        self.dp_cost, self.tree_choice, self.split_choice = (
            self._optimal_tree_dp(frequencies)
        )

        super().__init__(
            node_keys,
            access_seq=access_seq,
            insertion_strategy="fixed",
            tree_choice=self.tree_choice,
            split_choice=self.split_choice,
        )

    @classmethod
    def _optimal_tree_dp(cls, frequencies):
        """
        Compute the minimum costs and optimal tree and split choices for every key interval using dynamic programming.

        Parameters
        ----------
        frequencies : list of int
            The frequencies of each key in the access sequence.

        Returns
        -------
        costs : list of list of list of float
            The minimum costs for each key interval and forest count.
        tree_choice : list of list of tuple
            The optimal root and forest counts for each key interval.
        split_choice : list of list of list of int
            The optimal split points for each key interval and forest count.
        """
        # Compute prefix sums of frequencies for efficient interval weight calculation.
        size = len(frequencies)
        prefix_sums = [0] * (size + 1)
        for index, frequency in enumerate(frequencies):
            prefix_sums[index + 1] = prefix_sums[index] + frequency

        # Initialize the cost, tree choice, and split choice matrices for dynamic programming.
        costs = [
            [[np.inf] * 4 for _ in range(size)]
            for _ in range(size)
        ]
        tree_choice = [[None] * size for _ in range(size)]
        split_choice = [
            [[None] * 4 for _ in range(size)]
            for _ in range(size)
        ]

        # Fill the cost, tree choice, and split choice matrices using dynamic programming.
        # Consider all possible roots and forest counts for the current interval and choose the one with the minimum cost.
        for interval_size in range(1, size + 1):
            for start in range(size - interval_size + 1):
                end = start + interval_size - 1
                weight = prefix_sums[end + 1] - prefix_sums[start]
                best_cost = np.inf

                for root in range(start, end + 1):
                    for left_count in range(4):
                        left_cost = cls._forest_cost(costs, start, root - 1, left_count)
                        for right_count in range(4 - left_count):
                            right_cost = cls._forest_cost(costs, root + 1, end, right_count)
                            cost = left_cost + right_cost + weight
                            if cost < best_cost:
                                best_cost = cost
                                tree_choice[start][end] = (
                                    root, left_count, right_count
                                )

                costs[start][end][1] = best_cost

                for count in range(2, 4):
                    best_cost = np.inf
                    for split in range(start, end):
                        cost = (
                            costs[start][split][1]
                            + cls._forest_cost(costs, split + 1, end, count - 1)
                        )
                        if cost < best_cost:
                            best_cost = cost
                            split_choice[start][end][count] = split
                    costs[start][end][count] = best_cost

        return costs, tree_choice, split_choice

    @staticmethod
    def _forest_cost(costs, start, end, count):
        """
        Compute the cost of a forest with a given number of roots for the specified interval.

        Parameters
        ----------
        costs : list of list of list of float
            The dynamic programming table containing minimum costs for each interval and forest count.
        start : int
            The starting index of the interval.
        end : int
            The ending index of the interval.
        count : int
            The number of roots in the forest.

        Returns
        -------
        float
            The minimum cost for the specified interval and forest count.
        """
        if start > end:
            return 0 if count == 0 else np.inf
        if not 1 <= count <= 3:
            return np.inf
        return costs[start][end][count]
    