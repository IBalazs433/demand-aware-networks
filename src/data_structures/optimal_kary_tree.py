"""
Class representing an Optimal k-ary Search Tree.
"""

from collections import Counter

import numpy as np
from .kary_tree import KaryTree


class OptimalKaryTree(KaryTree):
    """
    A class representing an Optimal k-ary Search Tree.

    The tree is constructed to minimize the total search cost for the given access sequence.

    Parameters
    ----------
    node_keys : iterable of int
        Unique keys to be stored in the tree.
    access_seq : iterable of int
        Accesses to keys in the tree; their frequencies determine the optimum.
    k : int, optional
        The maximum number of children per node (default is 3).

    Attributes
    ----------
    root : KaryNode or None
        The root node of the optimal k-ary tree.
    total_search_cost : int
        Cumulative number of nodes visited during all searches.
    cumulative_search_costs : list of int
        Cumulative search costs after each search.
    frequencies : collections.Counter
        The frequencies of each key in the access sequence.
    dp_cost : list
        Minimum cost for each key interval and number of forest roots.
    tree_choice : list
        Root index and left and right forest counts for each interval.
    split_choice : list
        Split points used to reconstruct forests with multiple roots.
    """

    def __init__(self, node_keys, access_seq, k=3):
        """
        Initialize an Optimal k-ary Search Tree.

        Parameters
        ----------
        node_keys : iterable of int
            The keys to be inserted into the k-ary tree.
        access_seq : iterable of int
            The sequence of keys to access after insertion.
        k : int, optional
            The maximum number of children per node (default is 3).
        """

        node_keys = sorted(list(node_keys))
        access_seq = list(access_seq)

        self.frequencies = Counter(access_seq)
        frequencies = [self.frequencies[key] for key in node_keys]

        self.dp_cost, self.tree_choice, self.split_choice = (
            self._optimal_kary_tree_dp(frequencies, k)
        )

        super().__init__(
            node_keys,
            access_seq=access_seq,
            k=k,
            insertion_strategy="fixed",
            tree_choice=self.tree_choice,
            split_choice=self.split_choice,
        )

    @classmethod
    def _optimal_kary_tree_dp(cls, frequencies, k):
        """
        Compute the minimum costs and optimal tree and split choices for every key interval using dynamic programming.

        Parameters
        ----------
        frequencies : list of int or None
            The frequencies of each key in the access sequence.
        k : int
            The maximum number of children per node.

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
            [[np.inf] * (k + 1) for _ in range(size)]
            for _ in range(size)
        ]
        tree_choice = [[None] * size for _ in range(size)]
        split_choice = [
            [[None] * (k + 1) for _ in range(size)]
            for _ in range(size)
        ]

        # Fill the cost, tree choice, and split choice matrices using dynamic programming.
        # Consider all possible roots and forest counts for the current interval and choose 
        for interval_size in range(1, size + 1):
            for start in range(size - interval_size + 1):
                end = start + interval_size - 1
                weight = prefix_sums[end + 1] - prefix_sums[start]
                best_cost = np.inf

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
                    best_cost = np.inf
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
    def _forest_cost(costs, start, end, count, k):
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
        k : int
            The maximum number of roots allowed in the forest.

        Returns
        -------
        float
            The minimum cost for the specified interval and forest count.
        """
        if start > end:
            return 0 if count == 0 else np.inf
        if not 1 <= count <= k:
            return np.inf
        return costs[start][end][count]
    