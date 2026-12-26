"""
Class for optimal k-ary tree networks.
"""

from __future__ import annotations

from collections.abc import Iterable
from math import inf

from .kary_tree_network import KAryTreeNetwork
from .binary_optimal_tree_network import BinaryOptimalTreeNetwork as OptimalBST
from ..data_structures.kary_optimal_search_tree import DPCost
from ..data_structures.kary_search_tree import SplitChoice, TreeChoices
from ..nodes.kary_node import KAryNode


class OptimalKAryTreeNetwork(KAryTreeNetwork):
    """
    Minimize total path length over static interval trees.

    Children partition the keys below and above the root separately.
    Each partition consists of consecutive nonempty intervals.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        Each identifier from 0 to n - 1 exactly once.
    request_seq : Iterable[tuple[int, int]], default=()
        Requests represented as sender and receiver key pairs.
    k : int, default=3
        Maximum number of children per node, at least two.
    
    Attributes
    ----------
    root : KAryNode or None
        Root of the network, or None for an empty tree.
    request_seq : list[tuple[int, int]]
        Requests supplied to the constructor.
    num_requests : int
        Number of processed input pairs, including zero-cost pairs.
    total_service_cost, total_restructuring_cost : int
        Service and elementary restructuring units.
    total_communication_cost : int
        Service plus restructuring, excluding construction and lookup.
    cumulative_service_costs, cumulative_restructuring_costs, cumulative_communication_costs : list[int]
        Running totals in request order.
    average_service_cost, average_restructuring_cost, average_communication_cost : float
        Per-request means, zero for an empty sequence.
    Methods
    -------
    _interval_weights(num_nodes, request_matrix)
        Compute weights for routing requests in key intervals.
    _forest_cost(costs, i, j, count, k)
        Return the cost of a forest interval.
    _optimal_kary_network_dp(num_nodes, request_matrix, k)
        Build the optimal network reconstruction tables.

    Notes
    -----
    For an interval [i, j], the edge above its root carries exactly
    the requests with one endpoint inside it. Each path is counted
    once per edge. The full interval has external demand zero.
    The DP uses O(n^3 k) time and O(n^2 k) space for k <= n.
    This implementation caps the forest budget at n.
    """

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        request_seq: Iterable[tuple[int, int]] = (),
        k: int = 3,
    ) -> None:
        """
        Initialize a new optimal k-ary tree network.
        """
        node_keys_list: list[int] = sorted(node_keys)
        request_seq_list: list[tuple[int, int]] = list(request_seq)
        num_nodes: int = len(node_keys_list)

        if k < 2:
            raise ValueError("k must be at least 2")

        request_matrix: list[list[int]] = OptimalBST._build_request_matrix(
            num_nodes,
            request_seq_list,
        )
        tree_choice, split_choice = self._optimal_kary_network_dp(
            num_nodes,
            request_matrix,
            k,
        )

        super().__init__(
            node_keys=node_keys_list,
            request_seq=request_seq_list,
            k=k,
            insertion_strategy="fixed",
            tree_choice=tree_choice,
            split_choice=split_choice,
        )

    @staticmethod
    def _interval_weights(
        num_nodes: int,
        request_matrix: list[list[int]],
    ) -> list[list[int]]:
        """
        Compute W[i][j], the number of requests going in or out of the segment [i, j].

        Parameters
        ----------
        num_nodes : int
            The number of nodes in the network.
        request_matrix : list[list[int]]
            The request matrix where request_matrix[u][v] is the number of requests from node u to node v.

        Returns
        -------
        W : list[list[int]]
            The computed interval weights.
        """

        # Expanding [i, j-1] by j adds its incident demand. Requests
        # between j and the old interval must instead leave the cut.
        n = num_nodes
        weights = [[0] * n for _ in range(n)]
        for j, row in enumerate(request_matrix):
            incident = sum(row) + sum(r[j] for r in request_matrix) - 2 * row[j]
            weights[j][j] = incident
            inside = 0
            for i in range(j - 1, -1, -1):
                inside += row[i] + request_matrix[i][j]
                weights[i][j] = weights[i][j - 1] + incident - 2 * inside
        return weights

    def _assign_routing_keys(self, node: KAryNode) -> None:
        """
        Construct separators after attaching all child subtrees.

        Parameters
        ----------
        node : KAryNode
            Root of the current DP interval.

        Notes
        -----
        In the strict model, the separator after the last left child
        equals the parent identifier. With no left children, the first
        slot is empty and the first separator can hold that identifier.
        """
        super()._assign_routing_keys(node)
        left = sum(c is not None and c.key < node.key for c in node.children)
        node.routing_keys[max(0, left - 1)] = node.key

    @staticmethod
    def _forest_cost(
        costs: DPCost,
        i: int,
        j: int,
        count: int,
        k: int = 3,
    ) -> float:
        """
        Return the cost of a forest with ``count`` roots over ``[i, j]``.

        Parameters
        ----------
        costs : DPCost
            The DP cost table.
        i : int
            The starting index of the segment.
        j : int
            The ending index of the segment.
        count : int
            The number of roots in the forest.
        k : int, default=3
            The maximum number of children per node.

        Returns
        -------
        float
            The cost of the forest, or infinity if invalid.
        """
        if i > j:
            return 0 if count == 0 else inf
        if count < 1 or count > k:
            return inf
        return costs[i][j][count]

    @staticmethod
    def _forest_segments(
        split_choice: SplitChoice,
        i: int,
        j: int,
        t: int,
    ) -> list[tuple[int, int]]:
        """
        Return the optimal segments of a forest partition.

        Parameters
        ----------
        split_choice : SplitChoice
            The DP split choices for the optimal partition.
        i : int
            The starting index of the segment.
        j : int
            The ending index of the segment.
        t : int
            The number of trees to split the segment into.

        Returns
        -------
        list[tuple[int, int]]
            A list of segments representing the optimal partition.
        """
        if t == 0 and i > j:
            return []
        segments = []
        while t > 1:
            split = split_choice[i][j][t]
            segments.append((i, split))
            i = split + 1
            t -= 1
        segments.append((i, j))
        return segments

    @classmethod
    def _forest_roots(
        cls,
        tree_choice: TreeChoices,
        split_choice: SplitChoice,
        i: int,
        j: int,
        t: int,
    ) -> list[int]:
        """
        Return the roots of the trees in an optimal forest partition.

        Parameters
        ----------
        tree_choice : TreeChoices
            The DP tree choices for the optimal partition.
        split_choice : SplitChoice
            The DP split choices for the optimal partition.
        i : int
            The starting index of the segment.
        j : int
            The ending index of the segment.
        t : int
            The number of trees to split the segment into.

        Returns
        -------
        list[int]
            The roots of the trees in the optimal forest partition.
        """
        return [
            tree_choice[start][end][0]
            for start, end in cls._forest_segments(split_choice, i, j, t)
        ]

    @classmethod
    def _optimal_kary_network_dp(
        cls,
        num_nodes: int,
        request_matrix: list[list[int]],
        k: int,
    ) -> tuple[TreeChoices, SplitChoice]:
        """
        Minimize the sum of edge contributions over ordered forests.

        Parameters
        ----------
        num_nodes : int
            Number of network nodes.
        request_matrix : list[list[int]]
            Directed counts indexed by sender and receiver.
        k : int
            Maximum total number of child subtrees.

        Returns
        -------
        tree_choice : TreeChoices
            Root index and left and right tree counts for each interval.
        split_choice : SplitChoice
            Last index of the first component of each feasible forest.

        Notes
        -----
        For each candidate root, scan left counts in decreasing order.
        The right budget then grows, so one running minimum suffices.
        Ties favor the smallest root, then the smallest left and right
        counts, matching the original nested loops.
        """
        n = num_nodes
        limit = min(k, n)
        side = min(limit, k - 1)
        weights = cls._interval_weights(n, request_matrix)
        costs = [[[inf] * (limit + 1) for _ in range(n)] for _ in range(n)]
        trees: TreeChoices = [[None] * n for _ in range(n)]
        splits: SplitChoice = [
            [[None] * (limit + 1) for _ in range(n)] for _ in range(n)
        ]
        empty = [0] + [inf] * limit
        for length in range(1, n + 1):
            for i in range(n - length + 1):
                j = i + length - 1
                row = costs[i][j]
                capacity = min(limit, length - 1)
                for r in range(i, j + 1):
                    left = costs[i][r - 1] if r > i else empty
                    right = costs[r + 1][j] if r < j else empty
                    b = 0
                    best = inf
                    for budget in range(capacity + 1):
                        if budget <= side and right[budget] < right[b]:
                            b = budget
                        a = capacity - budget
                        if a > side or a > r - i:
                            continue
                        value = left[a] + right[b]
                        if value < row[1] and value <= best:
                            best = value
                            choice = (r, a, b)
                    if best < row[1]:
                        row[1] = best
                        trees[i][j] = choice
                row[1] += weights[i][j]

                for t in range(2, min(limit, length) + 1):
                    for l in range(i, j - t + 2):
                        value = costs[i][l][1] + costs[l + 1][j][t - 1]
                        if value < row[t]:
                            row[t] = value
                            splits[i][j][t] = l
        return trees, splits
