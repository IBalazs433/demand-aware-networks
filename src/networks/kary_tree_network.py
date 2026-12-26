"""Static k-ary tree network."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from ..data_structures.kary_search_tree import KArySearchTree, SplitChoice, TreeChoices
from ..nodes.kary_node import KAryNode


class KAryTreeNetwork(KArySearchTree):
    """
    Serve pairwise requests on a fixed k-ary search tree.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        Distinct identifiers from 0 to n - 1.
    request_seq : Iterable[tuple[int, int]], default=()
        Ordered pairs of existing sender and receiver identifiers.
    k : int, default=3
        Maximum number of children per node, at least two.
    insertion_strategy : {"fixed", "random"}, default="random"
        Reconstruct a tree from DP choices or sample random partitions.
    seed : int or None, default=None
        Seed used for random construction.
    tree_choice : TreeChoices or None, default=None
        Root indices and child counts required for fixed construction.
    split_choice : SplitChoice or None, default=None
        Forest split positions required for fixed construction.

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

    Notes
    -----
    Service costs the distance in edges. The topology stays fixed, so
    restructuring costs zero. Missing endpoints and self-requests cost zero.
    """

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        request_seq: Iterable[tuple[int, int]] = (),
        k: int = 3,
        insertion_strategy: Literal["fixed", "random"] = "random",
        seed: int | None = None,
        tree_choice: TreeChoices | None = None,
        split_choice: SplitChoice | None = None,
    ) -> None:
        """Build the network before serving requests in input order."""
        self.request_seq = list(request_seq)
        super().__init__(
            node_keys=node_keys,
            k=k,
            insertion_strategy=insertion_strategy,
            seed=seed,
            tree_choice=tree_choice,
            split_choice=split_choice,
        )
        self.total_service_cost: int = 0
        self.cumulative_service_costs: list[int] = []
        for sender, receiver in self.request_seq:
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

    def _find_node_and_depth(self, key: int) -> tuple[KAryNode | None, int]:
        """Return a node and its depth, or None and the empty position depth."""
        node = self.root
        depth = 0
        while node is not None and node.key != key:
            node = node.children[node.child_index_for(key)]
            depth += 1
        return node, depth

    def _find_node_depth(self, key: int) -> int:
        """Return the depth reached by a search."""
        return self._find_node_and_depth(key)[1]

    def _lca(self, key1: int, key2: int) -> tuple[KAryNode | None, int]:
        """Follow the common search path until an endpoint or a fork."""
        node = self.root
        depth = 0
        while node is not None:
            if node.key in (key1, key2):
                break
            slot = node.child_index_for(key1)
            if slot != node.child_index_for(key2):
                break
            node = node.children[slot]
            depth += 1
        return node, depth

    def _request(self, sender_key: int, receiver_key: int) -> int | None:
        """Charge the path distance, returning None for a missing endpoint."""
        sender, ds = self._find_node_and_depth(sender_key)
        receiver, dr = self._find_node_and_depth(receiver_key)
        distance = None
        if sender is not None and receiver is not None:
            _, depth = self._lca(sender_key, receiver_key)
            distance = ds + dr - 2 * depth
            self.total_service_cost += distance
        self.cumulative_service_costs.append(self.total_service_cost)
        self.cumulative_restructuring_costs.append(self.total_restructuring_cost)
        return distance
