"""Static binary search tree network."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from ..data_structures import BinarySearchTree
from ..nodes import BinaryNode


class BinaryTreeNetwork(BinarySearchTree):
    """
    Serve pairwise requests on a fixed binary search tree.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        Distinct identifiers from 0 to n - 1 in insertion order.
    request_seq : Iterable[tuple[int, int]], default=()
        Ordered pairs of existing sender and receiver identifiers.
    insertion_strategy : {"fixed", "random"}, default="fixed"
        Insert in the supplied order or shuffle a copy before insertion.
    seed : int or None, default=None
        Seed used to reproduce the random topology.

    Attributes
    ----------
    root : BinaryNode or None
        Root of the network, or None for an empty tree.
    total_service_cost : int
        Sum of distances in edges between communicating endpoints.
    total_restructuring_cost : int
        Zero on a fixed topology.
    total_communication_cost : int
        Sum of service and restructuring costs.
    cumulative_service_costs, cumulative_restructuring_costs, cumulative_communication_costs : list[int]
        Running totals after each request.
    average_service_cost, average_restructuring_cost, average_communication_cost : float
        Per-request means, zero for an empty sequence.

    Notes
    -----
    Endpoint lookups do not contribute to the inherited search counters.
    Each request takes O(h + 1) time for a tree of height h.
    """

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        request_seq: Iterable[tuple[int, int]] = (),
        insertion_strategy: Literal["fixed", "random"] = "fixed",
        seed: int | None = None,
    ) -> None:
        """Build the tree before processing the requests in order."""
        super().__init__(
            node_keys=node_keys, insertion_strategy=insertion_strategy, seed=seed
        )
        self.total_service_cost: int = 0
        self.cumulative_service_costs: list[int] = []
        for sender, receiver in request_seq:
            self._request(sender, receiver)

    @property
    def num_requests(self) -> int:
        """Number of processed input pairs."""
        return len(self.cumulative_service_costs)

    @property
    def total_communication_cost(self) -> int:
        """Service plus elementary restructuring units."""
        return self.total_service_cost + self.total_restructuring_cost

    @property
    def cumulative_communication_costs(self) -> list[int]:
        """Combined running totals in request order, computed on demand."""
        return [
            service + adjustment
            for service, adjustment in zip(
                self.cumulative_service_costs, self.cumulative_restructuring_costs
            )
        ]

    def _per_request(self, total: int) -> float:
        return total / self.num_requests if self.num_requests else 0.0

    @property
    def average_service_cost(self) -> float:
        """Mean service cost per request."""
        return self._per_request(self.total_service_cost)

    @property
    def average_restructuring_cost(self) -> float:
        """Mean elementary restructuring units per request."""
        return self._per_request(self.total_restructuring_cost)

    @property
    def average_communication_cost(self) -> float:
        """Mean combined cost per request."""
        return self._per_request(self.total_communication_cost)

    def _find_node_and_depth(self, key: int) -> tuple[BinaryNode | None, int]:
        """Return a node and its depth, or None and the insertion depth."""
        node = self.root
        depth = 0
        while node is not None and node.key != key:
            node = node.left if key < node.key else node.right
            depth += 1
        return node, depth

    def _find_node_depth(self, key: int) -> int:
        """Find the depth of a node or its insertion position."""
        return self._find_node_and_depth(key)[1]

    def _lca(self, key1: int, key2: int) -> int:
        """Find the depth of the lowest common ancestor of two present keys."""
        lo, hi = sorted((key1, key2))
        node = self.root
        depth = 0
        while node is not None and not lo <= node.key <= hi:
            node = node.left if hi < node.key else node.right
            depth += 1
        return depth

    def _request(self, sender_key: int, receiver_key: int) -> int | None:
        """Return the distance, or None for a missing endpoint at zero cost."""
        sender, ds = self._find_node_and_depth(sender_key)
        receiver, dr = self._find_node_and_depth(receiver_key)
        distance = None
        if sender is not None and receiver is not None:
            distance = ds + dr - 2 * self._lca(sender_key, receiver_key)
            self.total_service_cost += distance
        self.cumulative_service_costs.append(self.total_service_cost)
        self.cumulative_restructuring_costs.append(self.total_restructuring_cost)
        return distance
