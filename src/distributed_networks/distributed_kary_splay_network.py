"""
Class for a distributed concurrent k-ary self-adjusting network.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from src.data_structures import KArySplayTree, SplitChoice, TreeChoices
from src.distributed_networks.distributed_network import DistributedNetworkMixin
from src.nodes import DistributedKAryNode


class DistributedKArySplayTreeNetwork(DistributedNetworkMixin, KArySplayTree):
    """
    Class for a distributed concurrent k-ary self-adjusting network.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        The keys to insert into the network.
    request_seq : Iterable[tuple[int, int]], default=()
        Requests represented as sender and receiver key pairs.
    k : int, default=3
        The maximum number of children per node.
    insertion_strategy : Literal["fixed", "random"], default="random"
        The strategy for constructing the initial network.
    seed : int | None, default=None
        The random seed used when insertion_strategy is "random".
    tree_choice : TreeChoices | None, default=None
        Dynamic-programming choices for fixed construction.
    split_choice : SplitChoice | None, default=None
        Dynamic-programming split choices for fixed construction.

    Attributes
    ----------
    request_seq : list[tuple[int, int]]
        The sequence of requests to process.
    rounds : int
        The number of rounds needed to serve all requests.
    node_class : type[DistributedKAryNode]
        The class used for network nodes.

    Methods
    -------
    _search_child(node, key)
        Return the child used to reach a key.
    _subtree_contains(node, key)
        Return whether routing reaches a key in the subtree.
    _step(node, other, lca)
        Perform one distributed k-ary splay step.
    """

    node_class: type[DistributedKAryNode] = DistributedKAryNode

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
        """
        Initialize a new distributed k-ary splay network.
        """
        if k < 1:
            raise ValueError("k must be at least 1")

        self.request_seq: list[tuple[int, int]] = list(request_seq)
        super().__init__(
            node_keys, k=k, insertion_strategy=insertion_strategy, seed=seed,
            tree_choice=tree_choice, split_choice=split_choice,
        )
        self._run_requests()

    @staticmethod
    def _search_child(
        node: DistributedKAryNode,
        key: int,
    ) -> DistributedKAryNode | None:
        """
        Return the child that should be followed to reach a key.

        Parameters
        ----------
        node : DistributedKAryNode
            The node whose child is to be determined.
        key : int
            The key to locate in the subtree.
        Returns
        -------
        DistributedKAryNode | None
            The child node that should be followed.
        """
        return node.children[node.child_index_for(key)]

    @staticmethod
    def _subtree_contains(
        node: DistributedKAryNode,
        key: int,
    ) -> bool:
        """
        Check whether routing reaches the key in the subtree.

        Parameters
        ----------
        node : DistributedKAryNode
            The root of the subtree to be checked.
        key : int
            The key to locate in the subtree.

        Returns
        -------
        bool
            True if the subtree contains the key, False otherwise.
        """
        return node.routes_to(key)

    def _step(
        self,
        node: DistributedKAryNode,
        other: DistributedKAryNode,
        lca: DistributedKAryNode,
    ) -> None:
        """
        Perform one distributed k-ary splay step.

        Parameters
        ----------
        node : DistributedKAryNode
            The node to be adjusted.
        other : DistributedKAryNode
            The other node involved in the operation.
        lca : DistributedKAryNode
            The lowest common ancestor of the node and the other node.
        """
        if self._is_zig(node, other, lca):
            self._k_semi_splay(node)
        else:
            self._k_splay(node)
