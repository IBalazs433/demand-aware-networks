"""
Class for Optimal k-ary Search Tree Network.
"""

import numpy as np

from .kary_network import KaryTreeNetwork
from .optimal_bst_network import OptimalBinarySearchTreeNetwork as OptimalBST


class OptimalKaryTreeNetwork(KaryTreeNetwork):
    """
    A k-ary search tree network built to minimize communication cost.

    Parameters
    ----------
    node_keys : iterable of int
        The keys to insert into the network.
    request_seq : iterable of tuple[int, int]
        Requests represented as ``(sender_key, receiver_key)`` pairs.
    k : int, default=3
        The maximum number of children per node.

    Attributes
    ----------
    root : KAryNode
        The root node of the k-ary search tree.
    total_communication_cost : int
        The total communication cost incurred by the network.
    cumulative_communication_costs : list of int
        The cumulative communication costs after each request.
    """

    def __init__(self, node_keys=(), request_seq=(), k=3):
        """
        Initialize the optimal k-ary search tree network.

        Parameters
        ----------
        node_keys : iterable of int
            The keys to insert into the network.
        request_seq : iterable of tuple[int, int]
            Requests represented as ``(sender_key, receiver_key)`` pairs.
        k : int, default=3
            The maximum number of children per node.
        """
        node_keys = sorted(list(node_keys))
        request_seq = list(request_seq)
        num_nodes = len(node_keys)


        request_matrix = OptimalBST._build_request_matrix(num_nodes, request_seq)
        tree_choice, split_choice= self._optimal_kary_network_dp(num_nodes, request_matrix, k)

        super().__init__(
            node_keys=node_keys,
            request_seq=request_seq,
            k=k,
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
    def _forest_cost(costs, i, j, count, k=3):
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
        k : int, optional
            The maximum number of children per node (default is 3).

        Returns
        -------
        int
            The cost of the forest, or infinity if invalid.
        """
        if i > j:
            return 0 if count == 0 else np.inf
        if count < 1 or count > k:
            return np.inf
        return costs[i][j][count]

    @staticmethod
    def _forest_segments(split_choice, i, j, t):
        """
        Return the optimal segments of a forest partition.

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
            split = split_choice[i][j][t]
            segments.append((i, split))
            i = split + 1
            t -= 1
        segments.append((i, j))
        return segments

    @classmethod
    def _forest_roots(cls, tree_choice, split_choice, i, j, t):
        """
        Return the roots of the trees in an optimal forest partition.

        Parameters
        ----------
        tree_choice : list of list of list of int
            The DP tree choices for the optimal partition.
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
            The roots of the trees in the optimal forest partition.
        """
        return [
            tree_choice[start][end][0]
            for start, end in cls._forest_segments(split_choice, i, j, t)
        ]

    @classmethod
    def _optimal_kary_network_dp(cls, num_nodes, request_matrix, k):
        """
        Build the cost and reconstruction tables for an optimal k-ary network.

        Parameters
        ----------
        num_nodes : int
            The number of nodes in the network.
        request_matrix : list of list of int
            The request matrix where request_matrix[u][v] is the number of requests from node u to node v.
        k : int
            The arity of the network (number of children per node).

        Returns
        -------
        dp_cost : list of list of list of int
            The DP cost table.
        tree_choice : list of list of list of int
            The DP tree choices for the optimal partition.
        split_choice : list of list of list of int
            The DP split choices for the optimal partition.
        """
        n = num_nodes
        W = cls._interval_weights(n, request_matrix)

        # Initialize DP tables for k-ary network
        dp_cost = [[[np.inf] * (k + 1) for _ in range(n)] for _ in range(n)]
        tree_choice = [[None] * n for _ in range(n)]
        split_choice = [[[None] * (k + 1) for _ in range(n)] for _ in range(n)]

        for length in range(1, n + 1):
            for i in range(n - length + 1):
                j = i + length - 1

                # t = 1: choose a root and split the remaining nodes into left and right subtrees
                best_cost = np.inf
                best_choice = None
                for root in range(i, j + 1):
                    for left_count in range(k + 1):
                        left_cost = cls._forest_cost(
                            dp_cost, i, root - 1, left_count, k
                        )
                        if left_cost == np.inf:
                            continue
                        for right_count in range(k + 1 - left_count):
                            right_cost = cls._forest_cost(
                                dp_cost,
                                root + 1,
                                j,
                                right_count,
                                k,
                            )
                            if right_cost == np.inf:
                                continue
                            cost = left_cost + right_cost + W[i][j]
                            if cost < best_cost:
                                best_cost = cost
                                best_choice = (
                                    root,
                                    left_count,
                                    right_count,
                                )

                dp_cost[i][j][1] = best_cost
                tree_choice[i][j] = best_choice

                # t > 1: first tree on [i, split], remaining t - 1 trees on [split + 1, j]
                for count in range(2, k + 1):
                    best_cost = np.inf
                    best_split = None
                    for split in range(i, j):
                        cost = dp_cost[i][split][1] + cls._forest_cost(
                            dp_cost,
                            split + 1,
                            j,
                            count - 1,
                            k,
                        )
                        if cost < best_cost:
                            best_cost = cost
                            best_split = split
                    dp_cost[i][j][count] = best_cost
                    split_choice[i][j][count] = best_split

        return tree_choice, split_choice
