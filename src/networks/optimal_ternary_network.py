"""
Class for Optimal Ternary Search Tree Network.
"""

import numpy as np

from .ternary_network import TernaryTreeNetwork
from .optimal_bst_network import OptimalBinarySearchTreeNetwork as OptimalBST


class OptimalTernaryTreeNetwork(TernaryTreeNetwork):
    """
    A ternary search tree network built to minimize communication cost for a request sequence.

    Parameters
    ----------
    node_keys : iterable of int
        The keys to insert into the network.
    request_seq : iterable of tuple[int, int]
        Requests represented as ``(sender_key, receiver_key)`` pairs.

    Attributes
    ----------
    root : TernaryNode or None
        The root node of the network.
    total_communication_cost : int
        Total communication cost for the request sequence.
    cumulative_communication_costs : list of int
        Cumulative communication cost after each request.
    """

    def __init__(self, node_keys=(), request_seq=()):
        """
        Initialize the optimal ternary search tree network.

        Parameters
        ----------
        node_keys : iterable of int, optional
            The keys to insert into the network.
        request_seq : iterable of tuple[int, int], optional
            Requests represented as ``(sender_key, receiver_key)`` pairs.
        """
        node_keys = sorted(list(node_keys))
        request_seq = list(request_seq)
        num_nodes = len(node_keys)

        request_matrix = OptimalBST._build_request_matrix(num_nodes, request_seq)
        tree_choice, split_choice= self._optimal_ternary_network_dp(num_nodes, request_matrix)

        super().__init__(
            node_keys=node_keys,
            request_seq=request_seq,
            insertion_strategy="fixed",
            tree_choice=tree_choice,
            split_choice=split_choice,
        )

    @staticmethod
    def _interval_weights(num_nodes, request_matrix):
        """
        Compute W[i][j], the number of requests going in or out of the segment [i, j].

        Parameters
        ----------
        num_nodes : int
            The number of nodes in the network.
        request_matrix : list of list of int
            The request matrix where request_matrix[u][v] is the number of requests from node u to node v.

        Returns
        -------
        W : list of list of int
            The computed interval weights.
        """
        n = num_nodes
        sym = [[request_matrix[u][v] + request_matrix[v][u] for v in range(n)] for u in range(n)]

        prefix = [[0] * (n + 1) for _ in range(n + 1)]
        for u in range(n):
            for v in range(n):
                prefix[u + 1][v + 1] = (
                    prefix[u][v + 1] + prefix[u + 1][v] - prefix[u][v] + sym[u][v]
                )

        row_prefix = [0] * (n + 1)
        for u in range(n):
            row_prefix[u + 1] = row_prefix[u] + sum(sym[u])

        W = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                inside = (
                    prefix[j + 1][j + 1] - prefix[i][j + 1]
                    - prefix[j + 1][i] + prefix[i][i]
                )
                W[i][j] = row_prefix[j + 1] - row_prefix[i] - inside
        return W

    @staticmethod
    def _forest_cost(costs, i, j, count):
        """
        Return the cost of a forest with ``count`` roots over ``[i, j]``.

        Parameters
        ----------
        costs : list of list of list of int
            The DP cost table.
        i : int
            The starting index of the segment.
        j : int
            The ending index of the segment.
        count : int
            The number of roots in the forest.

        Returns
        -------
        int
            The cost of the forest, or infinity if invalid.
        """
        if i > j:
            return 0 if count == 0 else np.inf
        if count < 1 or count > 3:
            return np.inf
        return costs[i][j][count]

    @staticmethod
    def _forest_segments(split_choice, i, j, t):
        """
        Segments of the trees in the optimal partition of [i, j] into t trees.

        Parameters
        ----------
        split_choice : list of list of list of int
            The DP split choices for the optimal partition.
        i : int
            The starting index of the segment.
        j : int
            The ending index of the segment.
        t : int
            The number of trees to split the segment into.

        Returns
        -------
        list of tuple[int, int]
            A list of segments representing the optimal partition.
        """
        segments = []
        while t > 1:
            l = split_choice[i][j][t]
            segments.append((i, l))
            i = l + 1
            t -= 1
        segments.append((i, j))
        return segments

    @classmethod
    def _forest_roots(cls, tree_choice, split_choice, i, j, t):
        """
        Roots of the trees in the optimal partition of [i, j] into t trees.

        Parameters
        ----------
        tree_choice : list of list of tuple
            The DP choices for the optimal trees.
        split_choice : list of list of list of int
            The DP split choices for the optimal partition.
        i : int
            The starting index of the segment.
        j : int
            The ending index of the segment.
        t : int
            The number of trees to split the segment into.

        Returns
        -------
        list of int
            The roots of the trees in the optimal partition.
        """
        return [
            tree_choice[a][b][0]
            for a, b in cls._forest_segments(split_choice, i, j, t)
        ]

    @classmethod
    def _optimal_ternary_network_dp(cls, num_nodes, request_matrix):
        """
        Run the dynamic program for the optimal routing-based 3-ary search tree network.

        Parameters
        ----------
        num_nodes : int
            The number of nodes in the network.
        request_matrix : list of list of int
            The matrix of request counts between nodes.

        Returns
        -------
        tuple
            A tuple containing the DP tree choice table, and the split choice table.
        """
        n = num_nodes
        W = cls._interval_weights(n, request_matrix)

        # Initialize DP tables for ternary network (k = 3)
        dp_cost = [[[np.inf] * (4) for _ in range(n)] for _ in range(n)]
        tree_choice = [[None] * n for _ in range(n)]
        split_choice = [[[None] * (4) for _ in range(n)] for _ in range(n)]

        for length in range(1, n + 1):
            for i in range(0, n - length + 1):
                j = i + length - 1

                # t = 1: choose a root r, the rest is split into d_left + d_right subtrees
                best_cost = np.inf
                best_choice = None
                for r in range(i, j + 1):
                    for d_left in range(0, 4):
                        left = cls._forest_cost(dp_cost, i, r - 1, d_left)
                        if left == np.inf:
                            continue
                        for d_right in range(0, 4 - d_left):
                            right = cls._forest_cost(dp_cost, r + 1, j, d_right)
                            if right == np.inf:
                                continue
                            cost = left + right + W[i][j]
                            if cost < best_cost:
                                best_cost = cost
                                best_choice = (r, d_left, d_right)
                dp_cost[i][j][1] = best_cost
                tree_choice[i][j] = best_choice

                # t > 1: first tree on [i, l], remaining t - 1 trees on [l + 1, j]
                for t in range(2, 4):
                    best_cost = np.inf
                    best_split = None
                    for l in range(i, j):
                        cost = dp_cost[i][l][1] + cls._forest_cost(
                            dp_cost, l + 1, j, t - 1
                        )
                        if cost < best_cost:
                            best_cost = cost
                            best_split = l
                    dp_cost[i][j][t] = best_cost
                    split_choice[i][j][t] = best_split

        return tree_choice, split_choice
