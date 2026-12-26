"""Sequential k-ary SplayNet."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from ..data_structures.kary_search_tree import SplitChoice, TreeChoices
from ..data_structures.kary_splay_tree import KArySplayTree
from ..nodes.kary_node import KAryNode


class KArySplayTreeNetwork(KArySplayTree):
    """
    Bring each pair of distinct endpoints together by double-splaying.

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
    num_single_steps, num_double_steps : int
        Counts of semi-splays and full splays across both endpoints.
    total_work, average_work : int, float
        Total restructuring steps and mean steps per input pair.
    makespan : int
        Sequential rounds summed over requests.
    cumulative_work, cumulative_makespans : list[int]
        Running step and round counts.

    Notes
    -----
    A successful distinct pair costs one service unit. A k-semi-splay
    costs one restructuring unit and a full k-splay costs two. Each
    operation counts as one unit of work and takes one round. The final
    round includes communication. A valid request takes at least one round.
    A self-request or missing endpoint costs zero and uses no rounds.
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
        self.num_single_steps = 0
        self.num_double_steps = 0
        self.makespan = 0
        self.cumulative_work: list[int] = []
        self.cumulative_makespans: list[int] = []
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

    @property
    def total_work(self) -> int:
        """Each semi-splay or full splay contributes one unit."""
        return self.num_single_steps + self.num_double_steps

    @property
    def average_work(self) -> float:
        """Mean number of restructuring steps per input pair."""
        return self._per_request(self.total_work)

    def _search(self, key: int) -> KAryNode | None:
        """Locate a node without changing the topology or counters."""
        node = self.root
        while node is not None and node.key != key:
            node = node.children[node.child_index_for(key)]
        return node

    @staticmethod
    def _common_ancestor(first: KAryNode, second: KAryNode) -> KAryNode:
        """Find the first shared ancestor using two parent chains."""
        a, b = first, second
        while a is not b:
            a = a.parent if a is not None else second
            b = b.parent if b is not None else first
        if a is None:
            raise ValueError("Endpoints belong to different trees")
        return a

    def _lca(self, key1: int, key2: int) -> KAryNode | None:
        """Return the LCA, or None if either key is missing."""
        first, second = self._search(key1), self._search(key2)
        if first is None or second is None:
            return None
        return self._common_ancestor(first, second)

    def _request(
        self, sender_key: int, receiver_key: int
    ) -> tuple[KAryNode | None, KAryNode | None]:
        """Promote the sender to the original LCA, then the receiver below it."""
        sender = self._search(sender_key)
        receiver = self._search(receiver_key)
        if sender is not None and receiver is not None and sender is not receiver:
            ancestor = self._common_ancestor(sender, receiver)
            before = self.total_work
            self._splay_from_to(sender, ancestor.parent)
            self._splay_from_to(receiver, sender)
            self.total_service_cost += 1
            self.makespan += max(1, self.total_work - before)

        self.cumulative_service_costs.append(self.total_service_cost)
        self.cumulative_restructuring_costs.append(self.total_restructuring_cost)
        self.cumulative_work.append(self.total_work)
        self.cumulative_makespans.append(self.makespan)
        return sender, receiver

    def _splay_from_to(
        self, node: KAryNode | None, target: KAryNode | None
    ) -> None:
        """Promote to the parent boundary. The tree methods count rotation units."""
        if node is None or node is target:
            return
        while node.parent is not target:
            if node.parent is None:
                raise ValueError("target must be an ancestor of node")
            if node.parent.parent is target:
                self._k_semi_splay(node)
                self.num_single_steps += 1
            else:
                self._k_splay(node)
                self.num_double_steps += 1
