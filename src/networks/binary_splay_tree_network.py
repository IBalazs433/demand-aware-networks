"""Sequential binary SplayNet with separate service, rotation and step costs."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from ..data_structures import BinarySplayTree
from ..nodes import BinaryNode


class BinarySplayTreeNetwork(BinarySplayTree):
    """
    Bring each pair of distinct endpoints together by double-splaying.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        Distinct identifiers from 0 to n - 1.
    request_seq : Iterable[tuple[int, int]], default=()
        Ordered sender and receiver pairs processed after construction.
    insertion_strategy : {"fixed", "random"}, default="fixed"
        Use the supplied insertion order or shuffle it before insertion.
    seed : int or None, default=None
        Seed used for random construction.

    Attributes
    ----------
    total_service_cost : int
        One unit per successful request between distinct endpoints.
    total_restructuring_cost : int
        Individual rotations across both splays, also called total_rotations.
    total_communication_cost : int
        Service plus restructuring. Do not add rotations again.
    cumulative_service_costs, cumulative_restructuring_costs, cumulative_communication_costs : list[int]
        Running totals after each request.
    average_service_cost, average_restructuring_cost, average_communication_cost : float
        Per-request means, zero for an empty sequence.
    num_single_steps, num_double_steps : int
        Number of zig and double-rotation steps, respectively.
    total_work : int
        Number of restructuring steps across both splays.
    makespan : int
        Sequential rounds. Communication can finish in the last step's round.

    Notes
    -----
    A valid request takes at least one round. The sender is promoted even
    if the receiver was its parent. Missing endpoints and self-requests
    advance the histories but consume zero cost, work and rounds.
    """

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        request_seq: Iterable[tuple[int, int]] = (),
        insertion_strategy: Literal["fixed", "random"] = "fixed",
        seed: int | None = None,
    ) -> None:
        """Build the initial BST and process requests sequentially."""
        self.request_seq = list(request_seq)
        super().__init__(
            node_keys=node_keys, insertion_strategy=insertion_strategy, seed=seed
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
        """Each single or double rotation step contributes one unit."""
        return self.num_single_steps + self.num_double_steps

    @property
    def average_work(self) -> float:
        """Mean number of restructuring steps per input pair."""
        return self._per_request(self.total_work)

    def _search(self, key: int) -> BinaryNode | None:
        """Locate an endpoint without changing the tree or cost counters."""
        node = self.root
        while node is not None and node.key != key:
            node = node.left if key < node.key else node.right
        return node

    def _lca(self, key1: int, key2: int) -> BinaryNode | None:
        """Locate the lowest common ancestor of two present keys."""
        lo, hi = sorted((key1, key2))
        node = self.root
        while node is not None and not lo <= node.key <= hi:
            node = node.left if hi < node.key else node.right
        return node

    def _request(
        self, sender_key: int, receiver_key: int
    ) -> tuple[BinaryNode | None, BinaryNode | None]:
        """Promote the sender to the original LCA, then the receiver below it."""
        sender = self._search(sender_key)
        receiver = self._search(receiver_key)
        if sender is not None and receiver is not None and sender is not receiver:
            lca = self._lca(sender_key, receiver_key)
            if lca is None:
                raise RuntimeError("Present endpoints must have a common ancestor")
            before = self.total_work
            self._splay_from_to(sender, lca.parent)
            self._splay_from_to(receiver, sender)
            self.total_service_cost += 1
            self.makespan += max(1, self.total_work - before)

        self.cumulative_service_costs.append(self.total_service_cost)
        self.cumulative_restructuring_costs.append(self.total_restructuring_cost)
        self.cumulative_work.append(self.total_work)
        self.cumulative_makespans.append(self.makespan)
        return sender, receiver

    def _splay_from_to(
        self, node: BinaryNode | None, target: BinaryNode | None
    ) -> None:
        """Promote up to the parent boundary, counting one step per iteration."""
        if node is None or node is target:
            return
        while node.parent is not target:
            parent = node.parent
            if parent is None:
                raise ValueError("target must be an ancestor of node")
            grandparent = parent.parent
            if grandparent is target or grandparent is None:
                if node.is_left_child:
                    self._rotate_right(parent)
                else:
                    self._rotate_left(parent)
                self.num_single_steps += 1
                continue
            if node.is_left_child and parent.is_left_child:
                self._rotate_right(grandparent)
                self._rotate_right(parent)
            elif node.is_right_child and parent.is_right_child:
                self._rotate_left(grandparent)
                self._rotate_left(parent)
            elif node.is_left_child:
                self._rotate_right(parent)
                self._rotate_left(grandparent)
            else:
                self._rotate_left(parent)
                self._rotate_right(grandparent)
            self.num_double_steps += 1
