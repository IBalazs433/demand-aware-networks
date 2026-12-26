"""Round-based simulation of binary DiSplayNet."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from ..data_structures.binary_splay_tree import BinarySplayTree
from ..nodes.distributed_binary_node import DistributedBinaryNode
from .distributed_network import DistributedNetworkMixin


class DistributedBinarySplayTreeNetwork(DistributedNetworkMixin, BinarySplayTree):
    """
    Process binary communication requests using disjoint rotation clusters.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        Unique identifiers from 0 to n - 1.
    request_seq : Iterable[tuple[int, int]], default=()
        Pairs of distinct existing identifiers in arrival order.
    insertion_strategy : {"fixed", "random"}, default="random"
        Use the supplied insertion order or a shuffled copy.
    seed : int or None, default=None
        Seed used to reproduce the initial topology.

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
    See DistributedNetworkMixin for request histories and per-round metrics.
    Binary clusters reserve the nodes that own the modified child links.
    """

    node_class = DistributedBinaryNode

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        request_seq: Iterable[tuple[int, int]] = (),
        insertion_strategy: Literal["fixed", "random"] = "random",
        seed: int | None = None,
    ) -> None:
        """Build the tree and run the simulation to completion."""
        self.request_seq = list(request_seq)
        super().__init__(
            node_keys=node_keys, insertion_strategy=insertion_strategy, seed=seed
        )
        self._run_requests()

    def _insert(self, key: int) -> DistributedBinaryNode:
        """
        Insert a new leaf and refresh bounds up to the root.

        Parameters
        ----------
        key : int
            New identifier.

        Returns
        -------
        DistributedBinaryNode
            The inserted node.
        """
        node = super()._insert(key)
        ancestor = node
        while ancestor is not None:
            ancestor.update_subtree_bounds()
            ancestor = ancestor.parent
        return node

    @staticmethod
    def _search_child(node: DistributedBinaryNode, key: int) -> DistributedBinaryNode | None:
        """Choose the next child after excluding an exact match."""
        return node.left if key < node.key else node.right

    @staticmethod
    def _subtree_contains(node: DistributedBinaryNode, key: int) -> bool:
        """Check membership of an existing identifier using the BST bounds."""
        return node.smallest <= key <= node.largest

    @staticmethod
    def _update_rotated_bounds(node: DistributedBinaryNode) -> None:
        """Refresh the demoted node before its new parent."""
        node.update_subtree_bounds()
        if node.parent is not None:
            node.parent.update_subtree_bounds()

    def _rotate_left(self, node: DistributedBinaryNode) -> None:
        """Promote the right child and update the two affected ranges."""
        super()._rotate_left(node)
        self._update_rotated_bounds(node)

    def _rotate_right(self, node: DistributedBinaryNode) -> None:
        """Promote the left child and update the two affected ranges."""
        super()._rotate_right(node)
        self._update_rotated_bounds(node)

    def _rotate_up(self, node: DistributedBinaryNode) -> None:
        """Rotate a non-root node above its parent."""
        if node.is_left_child:
            self._rotate_right(node.parent)
        else:
            self._rotate_left(node.parent)

    def _step(self, node, other, lca) -> None:
        """
        Perform one authorized binary restructuring step.

        Parameters
        ----------
        node, other : DistributedBinaryNode
            Climbing endpoint and its communication partner.
        lca : DistributedBinaryNode
            Lowest common ancestor at proposal time.
        """
        parent = node.parent
        if self._is_zig(node, other, lca):
            self._rotate_up(node)
        elif node.is_left_child == parent.is_left_child:
            self._rotate_up(parent)
            self._rotate_up(node)
        else:
            self._rotate_up(node)
            self._rotate_up(node)
