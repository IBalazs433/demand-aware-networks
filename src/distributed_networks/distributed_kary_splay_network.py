"""Round-based simulation of distributed k-ary SplayNet."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from ..data_structures.kary_search_tree import SplitChoice, TreeChoices
from ..data_structures.kary_splay_tree import KArySplayTree
from ..nodes.distributed_kary_node import DistributedKAryNode
from .distributed_network import DistributedNetworkMixin


class DistributedKArySplayTreeNetwork(DistributedNetworkMixin, KArySplayTree):
    """
    Simulate concurrent semi-splays and full splays on a k-ary tree.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        Unique identifiers from 0 to n - 1.
    request_seq : Iterable[tuple[int, int]], default=()
        Ordered pairs of distinct existing identifiers.
    k : int, default=3
        Maximum number of children per node, at least two.
    insertion_strategy : {"fixed", "random"}, default="random"
        Reconstruct a topology from DP choices or sample random partitions.
    seed : int or None, default=None
        Seed used for random construction.
    tree_choice, split_choice : TreeChoices, SplitChoice, optional
        Root and partition tables required for fixed construction.
    cluster_policy : {"extended", "path"}, default="extended"
        Reserve all external child roots as in Chapter 5, or use the
        original path-only scheduler for comparison.

    Attributes
    ----------
    root : DistributedKAryNode or None
        Current root of the network.
    total_rotations : int
        One unit per semi-splay and two per full splay.
    total_communication_cost : int
        Combined communication and rotation units, as in the original API.
    total_steps : int
        Number of authorized rebuilds, each counted once.
    rounds : int
        Elapsed simulation rounds.

    Notes
    -----
    The scheduler and its counters are documented in DistributedNetworkMixin.
    It selects proposals centrally and does not simulate message latency.
    """

    node_class = DistributedKAryNode

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        request_seq: Iterable[tuple[int, int]] = (),
        k: int = 3,
        insertion_strategy: Literal["fixed", "random"] = "random",
        seed: int | None = None,
        tree_choice: TreeChoices | None = None,
        split_choice: SplitChoice | None = None,
        *,
        cluster_policy: Literal["extended", "path"] = "extended",
    ) -> None:
        """Construct the initial tree and process all requests."""
        if cluster_policy not in ("extended", "path"):
            raise ValueError("cluster_policy must be 'extended' or 'path'")
        self.cluster_policy = cluster_policy
        self.request_seq = list(request_seq)
        super().__init__(
            node_keys=node_keys, k=k, insertion_strategy=insertion_strategy,
            seed=seed, tree_choice=tree_choice, split_choice=split_choice,
        )
        self._run_requests()

    @staticmethod
    def _search_child(node: DistributedKAryNode, key: int) -> DistributedKAryNode | None:
        """Follow the child interval containing the requested key."""
        return node.children[node.child_index_for(key)]

    @staticmethod
    def _subtree_contains(node: DistributedKAryNode, key: int) -> bool:
        """Check membership by routing down from the subtree root."""
        return node.routes_to(key)

    def _cluster(self, node, other, lca) -> list[DistributedKAryNode]:
        """
        Reserve the nodes needed for one k-ary rebuild.

        Parameters
        ----------
        node, other : DistributedKAryNode
            Requester and its partner.
        lca : DistributedKAryNode
            Lowest common ancestor at the beginning of the round.

        Returns
        -------
        list of DistributedKAryNode
            Rebuilt nodes and the parent above them, if present. The
            extended policy also includes every external child root of
            a rebuilt node, even if its parent ultimately stays the same.
        """
        path = super()._cluster(node, other, lca)
        if self.cluster_policy == "path":
            return path
        size = 2 if self._is_zig(node, other, lca) else 3
        core = path[:size]
        external = [
            child for member in core for child in member.children
            if child is not None and child not in core
        ]
        return path + external

    def _step(self, node, other, lca) -> None:
        """
        Execute the selected promotion without crossing a waiting endpoint.

        Parameters
        ----------
        node, other : DistributedKAryNode
            Climbing endpoint and its partner.
        lca : DistributedKAryNode
            Lowest common ancestor used to select the step.
        """
        if self._is_zig(node, other, lca):
            self._k_semi_splay(node)
        else:
            self._k_splay(node)
