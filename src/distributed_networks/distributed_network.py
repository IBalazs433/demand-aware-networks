"""
Shared round-based request processing for distributed splay networks.
"""

from __future__ import annotations

from itertools import accumulate
from typing import Protocol

from ..nodes.distributed_states import NodeState


class DistributedNodeProtocol(Protocol):
    """
    Protocol for nodes used by the distributed network mixin.

    Attributes
    ----------
    key : int
        The identifier of the node.
    parent : DistributedNodeProtocol | None
        The parent of the node.
    state : NodeState
        The current distributed state of the node.
    """

    key: int
    parent: DistributedNodeProtocol | None
    state: NodeState


class DistributedNetworkMixin:
    """
    Simulate one arrival per round and select disjoint clusters centrally.

    Requests retain their pair until completion. Each free endpoint chooses
    its earliest unpaired request. Both endpoints must agree. Lower input
    indices have priority, with the sender first for a tie within a pair.

    Attributes
    ----------
    rounds : int
        Number of rounds from the first arrival through final completion.
    active_requests_per_round : list[int]
        Arrived, unfinished requests, including those still awaiting pairing.
    progressed_requests_per_round : list[int]
        Distinct requests with a step or communication, as in the original API.
    restructuring_requests_per_round : list[int]
        Distinct requests with at least one step, excluding communication alone.
    steps_per_round : list[int]
        Number of accepted clusters. Both endpoints may step in one round.
    completed_requests_per_round : list[int]
        Number of pairs that communicated after the round's updates.
    total_steps : int
        Work in steps. Each single or double promotion counts once.
    total_rotations : int
        Rotation units. Double promotions count twice.
    total_service_cost : int
        One unit per completed communication.
    total_communication_cost : int
        Legacy combined cost, equal to total_service_cost + total_rotations.
    cumulative_communication_costs, cumulative_rotations : list[int]
        Prefix sums of combined costs and rotation units in input order,
        independent of the order in which requests complete.
    completion_rounds : list[int]
        One-based completion round indexed by zero-based request index.

    Notes
    -----
    A request arriving at the beginning of round i + 1 can complete in
    that round. A step and the communication it enables may share a round.
    Proposal selection uses the pre-update tree. Winners are applied in
    priority order, then adjacency is checked on the updated tree.
    """

    def _run_requests(self) -> None:
        """Initialize the histories and aggregate per-request charges."""
        self.rounds = 0
        self.active_requests_per_round = []
        self.progressed_requests_per_round = []
        self.restructuring_requests_per_round = []
        self.steps_per_round = []
        self.completed_requests_per_round = []
        self.completion_rounds = [0] * len(self.request_seq)
        self.total_rotations = 0
        costs = self._serve_requests()
        self.total_steps = sum(self.steps_per_round)
        self.total_service_cost = sum(self.completed_requests_per_round)
        self.cumulative_rotations = list(accumulate(c - 1 for c in costs))
        self.cumulative_communication_costs = list(accumulate(costs))
        self.total_communication_cost = sum(costs)

    def _serve_requests(self) -> list[int]:
        """
        Process arrivals, pair endpoints, reserve clusters and serve neighbors.

        Returns
        -------
        list of int
            Combined service and rotation costs indexed by input position.

        Raises
        ------
        ValueError
            If a request has a missing endpoint or repeats the same node.
        RuntimeError
            If a round with pending requests has no step and no completion.
        """
        costs = [0] * len(self.request_seq)
        active = {}
        paired = {}
        previous = set()
        while active or self.rounds < len(costs):
            index = self.rounds
            self.rounds += 1
            if index < len(costs):
                u, v = self.request_seq[index]
                sender, receiver = self._search(u), self._search(v)
                if sender is None or receiver is None or sender is receiver:
                    raise ValueError(f"Invalid endpoints at request {index}: {(u, v)}")
                active[index] = (sender, receiver)
            self.active_requests_per_round.append(len(active))
            for node in previous:
                node.state = NodeState.PASSIVE

            self._pair_requests(active, paired)
            previous = {node for pair in paired.values() for node in pair}
            accepted = self._select_steps(paired)
            progressed = set()
            for index, _, node, other, lca, _ in accepted:
                before = self.total_rotations
                self._step(node, other, lca)
                costs[index] += self.total_rotations - before
                progressed.add(index)
            self.steps_per_round.append(len(accepted))
            self.restructuring_requests_per_round.append(len(progressed))

            completed = 0
            for index, (sender, receiver) in list(paired.items()):
                if self._adjacent(sender, receiver):
                    sender.state = receiver.state = NodeState.COMMUNICATING
                    costs[index] += 1
                    self.completion_rounds[index] = self.rounds
                    completed += 1
                    progressed.add(index)
                    del active[index], paired[index]
                else:
                    lca = self._lca(sender, receiver)
                    for node in (sender, receiver):
                        node.state = (
                            NodeState.WAITING if node is lca else NodeState.CLIMBING
                        )
            self.completed_requests_per_round.append(completed)
            self.progressed_requests_per_round.append(len(progressed))
            if not progressed:
                raise RuntimeError(f"No progress in round {self.rounds}")
        return costs

    @staticmethod
    def _pair_requests(active, paired) -> None:
        """
        Pair available endpoints that both prefer the same request.

        Parameters
        ----------
        active : dict
            Unfinished pairs in arrival order, keyed by request index.
        paired : dict
            Persistent pairs updated in place until their communication.
        """
        busy = {node for pair in paired.values() for node in pair}
        choices = {}
        for index, pair in active.items():
            if index not in paired:
                for node in pair:
                    choices.setdefault(node, index)
        for index, pair in active.items():
            if (index not in paired and busy.isdisjoint(pair)
                    and all(choices[node] == index for node in pair)):
                paired[index] = pair
                busy.update(pair)

    def _select_steps(self, paired):
        """
        Select steps using the tree before any link changes.

        Parameters
        ----------
        paired : dict
            Paired endpoints indexed by request priority.

        Returns
        -------
        list of tuple
            Request index, endpoint order, requester, partner, LCA and
            cluster for each authorized step. A member can vote only once.
            A waiting endpoint blocks proposals from later requests.
        """
        waiting = {}
        candidates = []
        votes = {}
        for index, (sender, receiver) in sorted(paired.items()):
            if self._adjacent(sender, receiver):
                waiting[sender] = waiting[receiver] = index
                continue
            lca = self._lca(sender, receiver)
            for order, (node, other) in enumerate(((sender, receiver), (receiver, sender))):
                if node is lca:
                    self._set_state(node, NodeState.WAITING)
                    waiting[node] = index
                    continue
                self._set_state(node, NodeState.CLIMBING)
                cluster = self._cluster(node, other, lca)
                candidates.append((index, order, node, other, lca, cluster))
                for member in cluster:
                    votes.setdefault(member, (index, order))
        accepted = []
        for candidate in candidates:
            index, order, _, _, _, cluster = candidate
            if all(votes[x] == (index, order) and waiting.get(x, index) >= index
                   for x in cluster):
                accepted.append(candidate)
        return accepted

    def _search(self, key: int) -> DistributedNodeProtocol | None:
        """
        Find a node without changing the tree or search costs.
        
        Parameters
        ----------
        key : int
            The key of the node to search for.

        Returns
        -------
        DistributedNodeProtocol | None
            The node with the specified key, or None if not found.
        """
        node = self.root
        while node is not None and node.key != key:
            node = self._search_child(node, key)
        return node

    @staticmethod
    def _set_state(node: DistributedNodeProtocol, state: NodeState) -> None:
        """
        Set a node state only while it is passive.

        Parameters
        ----------
        node : DistributedNodeProtocol
            The node whose state is to be set.
        state : NodeState
            The state to set for the node.
        """
        if node.state is NodeState.PASSIVE:
            node.state = state

    @staticmethod
    def _adjacent(
        node1: DistributedNodeProtocol,
        node2: DistributedNodeProtocol,
    ) -> bool:
        """
        Return whether two nodes are directly linked.

        Parameters
        ----------
        node1 : DistributedNodeProtocol
            The first node.
        node2 : DistributedNodeProtocol
            The second node.

        Returns
        -------
        bool
            True if the nodes are linked, False otherwise.
        """
        return node1.parent is node2 or node2.parent is node1

    def _lca(
        self,
        node1: DistributedNodeProtocol,
        node2: DistributedNodeProtocol,
    ) -> DistributedNodeProtocol:
        """
        Climb from node1 until its subtree contains node2.

        Parameters
        ----------
        node1 : DistributedNodeProtocol
            The first node.
        node2 : DistributedNodeProtocol
            The second node.

        Returns
        -------
        DistributedNodeProtocol
            The lowest common ancestor of the two nodes.
        """
        current_node = node1
        while not self._subtree_contains(current_node, node2.key):
            current_node = current_node.parent
        return current_node

    @staticmethod
    def _is_zig(
        node: DistributedNodeProtocol,
        other: DistributedNodeProtocol,
        lca: DistributedNodeProtocol,
    ) -> bool:
        """
        Choose a single promotion when the parent is the LCA or when
        a double promotion would pass the waiting partner.

        Parameters
        ----------
        node : DistributedNodeProtocol
            The node being moved.
        other : DistributedNodeProtocol
            The other endpoint of the step.
        lca : DistributedNodeProtocol
            The lowest common ancestor of the two nodes.

        Returns
        -------
        bool
            True if the step is a zig or semi-splay, False otherwise.
        """
        parent = node.parent
        return parent is lca or (parent.parent is lca and lca is other)

    def _cluster(
        self,
        node: DistributedNodeProtocol,
        other: DistributedNodeProtocol,
        lca: DistributedNodeProtocol,
    ) -> list[DistributedNodeProtocol]:
        """
        Reserve the promotion path and the parent just above it.

        Parameters
        ----------
        node : DistributedNodeProtocol
            The node being moved.
        other : DistributedNodeProtocol
            The other endpoint of the step.
        lca : DistributedNodeProtocol
            The lowest common ancestor of the two nodes.

        Returns
        -------
        list[DistributedNodeProtocol]
            The nodes whose child links change in the step of node.
        """
        parent = node.parent
        grandparent = parent.parent
        if self._is_zig(node, other, lca):
            members = (node, parent, grandparent)
        else:
            members = (node, parent, grandparent, grandparent.parent)
        return [member for member in members if member is not None]
