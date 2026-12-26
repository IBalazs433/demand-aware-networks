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
        Service plus elementary restructuring units.
    cumulative_communication_costs, cumulative_rotations : list[int]
        Prefix sums of combined costs and rotation units in input order,
        independent of the order in which requests complete.
    completion_rounds : list[int]
        One-based completion round indexed by zero-based request index.

    total_work, makespan : int
        Accepted steps and elapsed rounds, also exposed as total_steps and rounds.
    num_single_steps, num_double_steps : int
        Executed promotions costing one or two rotation units.
    cumulative_service_costs, cumulative_restructuring_costs, cumulative_work : list[int]
        Prefix totals in input order. Each completed request contributes one
        service unit. Either endpoint can contribute to the request's work.
    cumulative_makespans : list[int]
        First round by which every request through each input index has
        completed in this run. Later arrivals can affect these times.
    proposed_cluster_sizes, cluster_sizes : list[int]
        Member counts of all proposed and accepted clusters respectively,
        in round and priority order. A retry is a new proposal.
    cluster_proposals_per_round, rejected_clusters_per_round : list[int]
        Counts before approval and counts denied by the scheduler.
    cluster_rejection_rate : float or None
        Fraction of proposals denied, undefined without proposals.
    average_cluster_size, average_proposed_cluster_size : float or None
        Means over accepted clusters and all proposals, respectively.
        An empty sample gives None.

    Notes
    -----
    A request arriving at the beginning of round i + 1 can complete in
    that round. A step and the communication it enables may share a round.
    Proposal selection uses the pre-update tree. Winners are applied in
    priority order, then adjacency is checked on the updated tree.
    """

    @property
    def num_requests(self) -> int:
        """Number of supplied requests."""
        return len(self.request_seq)

    @property
    def total_communication_cost(self) -> int:
        """Combined service and restructuring units."""
        return self.total_service_cost + self.total_restructuring_cost

    def _per_request(self, total: int) -> float:
        return total / self.num_requests if self.num_requests else 0.0

    @property
    def average_service_cost(self) -> float:
        return self._per_request(self.total_service_cost)

    @property
    def average_restructuring_cost(self) -> float:
        return self._per_request(self.total_restructuring_cost)

    @property
    def average_communication_cost(self) -> float:
        return self._per_request(self.total_communication_cost)

    @property
    def total_work(self) -> int:
        """One unit per accepted promotion, regardless of rotation count."""
        return self.total_steps

    @property
    def average_work(self) -> float:
        return self._per_request(self.total_work)

    @property
    def makespan(self) -> int:
        return self.rounds

    @property
    def average_steps_per_round(self) -> float:
        return self.total_work / self.rounds if self.rounds else 0.0

    @property
    def average_progressed_requests_per_round(self) -> float:
        """Count each progressing request once per round."""
        return sum(self.progressed_requests_per_round) / self.rounds if self.rounds else 0.0

    @property
    def throughput(self) -> float:
        """Completed requests per round."""
        return self.total_service_cost / self.rounds if self.rounds else 0.0

    @property
    def total_cluster_proposals(self) -> int:
        return len(self.proposed_cluster_sizes)

    @property
    def total_established_clusters(self) -> int:
        return len(self.cluster_sizes)

    @property
    def total_rejected_clusters(self) -> int:
        return self.total_cluster_proposals - self.total_established_clusters

    @property
    def cluster_rejection_rate(self) -> float | None:
        if not self.total_cluster_proposals:
            return None
        return self.total_rejected_clusters / self.total_cluster_proposals

    @property
    def average_cluster_size(self) -> float | None:
        """Mean number of nodes in an established cluster."""
        if not self.cluster_sizes:
            return None
        return sum(self.cluster_sizes) / self.total_established_clusters

    @property
    def average_proposed_cluster_size(self) -> float | None:
        if not self.proposed_cluster_sizes:
            return None
        return sum(self.proposed_cluster_sizes) / self.total_cluster_proposals

    def _run_requests(self) -> None:
        """Collect round histories during execution and input-order totals after it."""
        self.rounds = 0
        self.active_requests_per_round = []
        self.progressed_requests_per_round = []
        self.restructuring_requests_per_round = []
        self.steps_per_round = []
        self.completed_requests_per_round = []
        self.completion_rounds = [0] * self.num_requests
        self.work_per_request = [0] * self.num_requests
        self.cluster_sizes: list[int] = []
        self.proposed_cluster_sizes: list[int] = []
        self.cluster_proposals_per_round: list[int] = []
        self.rejected_clusters_per_round: list[int] = []
        self.num_single_steps = 0
        self.num_double_steps = 0
        self.total_restructuring_cost = 0

        costs = self._serve_requests()
        self.total_steps = sum(self.steps_per_round)
        self.total_service_cost = sum(self.completed_requests_per_round)
        self.cumulative_service_costs = list(range(1, self.num_requests + 1))
        self.cumulative_restructuring_costs = list(accumulate(c - 1 for c in costs))
        self.cumulative_communication_costs = list(accumulate(costs))
        self.cumulative_work = list(accumulate(self.work_per_request))
        self.cumulative_makespans = list(accumulate(self.completion_rounds, max))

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
            sizes = []
            accepted = self._select_steps(paired, proposal_sizes=sizes)
            self.proposed_cluster_sizes.extend(sizes)
            self.cluster_proposals_per_round.append(len(sizes))
            self.rejected_clusters_per_round.append(len(sizes) - len(accepted))
            progressed = set()
            for index, _, node, other, lca, cluster in accepted:
                before = self.total_restructuring_cost
                self._step(node, other, lca)
                units = self.total_restructuring_cost - before
                if units == 1:
                    self.num_single_steps += 1
                elif units == 2:
                    self.num_double_steps += 1
                else:
                    raise RuntimeError(f"Expected one or two rotation units, got {units}")
                costs[index] += units
                self.work_per_request[index] += 1
                self.cluster_sizes.append(len(cluster))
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

    def _select_steps(self, paired, *, proposal_sizes: list[int] | None = None):
        """
        Select steps using the tree before any link changes.

        Parameters
        ----------
        paired : dict
            Paired endpoints indexed by request priority.
        proposal_sizes : list[int] or None
            Optional output list for the size of every proposal before voting.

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
                if proposal_sizes is not None:
                    proposal_sizes.append(len(cluster))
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
