"""
Class for a distributed self-adjusting binary search tree network.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from src.data_structures import BinarySplayTree
from src.distributed_networks.distributed_network import DistributedNetworkMixin
from src.nodes import DistributedBinaryNode


class DistributedBinarySplayTreeNetwork(DistributedNetworkMixin, BinarySplayTree):
    """
    Class representing a distributed, concurrent splay tree network.

    After initialization, all keys are inserted and the request sequence is
    processed round by round.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        The keys to insert into the network.
    request_seq : Iterable[tuple[int, int]], default=()
        Requests represented as sender and receiver key pairs.
    insertion_strategy : Literal["fixed", "random"], default="random"
        The strategy for inserting keys into the network.
    seed : int | None, default=None
        The random seed used when insertion_strategy is "random".

    Attributes
    ----------
    root : DistributedBinaryNode | None
        The root node of the network.
    request_seq : list[tuple[int, int]]
        The requests processed during initialization.
    total_communication_cost : int
        Total work performed by rotations and communication.
    cumulative_communication_costs : list[int]
        Cumulative work after each request.
    rounds : int
        Number of rounds needed to serve all requests.
    active_requests_per_round : list[int]
        Requests active at the start of each round.
    progressed_requests_per_round : list[int]
        Requests that progressed in each round.
    total_rotations : int
        Total number of rotations performed.

    Methods
    -------
    _insert(key)
        Insert a key and update subtree bounds.
    _rotate_left(node)
        Perform a left rotation and refresh bounds.
    _rotate_right(node)
        Perform a right rotation and refresh bounds.
    _step(node, other, lca)
        Perform one step toward the lowest common ancestor.
    """

    node_class: type[DistributedBinaryNode] = DistributedBinaryNode

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        request_seq: Iterable[tuple[int, int]] = (),
        insertion_strategy: Literal["fixed", "random"] = "random",
        seed: int | None = None,
    ) -> None:
        """
        Initialize a new distributed binary splay network.
        """
        self.request_seq: list[tuple[int, int]] = list(request_seq)

        super().__init__(
            node_keys=node_keys,
            insertion_strategy=insertion_strategy,
            seed=seed,
        )
        
        self._run_requests()

    def _insert(self, key: int) -> DistributedBinaryNode:
        """
        Insert a key and update subtree bounds on its path to the root.

        Parameters
        ----------
        key : int
            The key to insert.

        Returns
        -------
        DistributedBinaryNode
            The node corresponding to the inserted key.
        """
        node = super()._insert(key)
        ancestor = node
        while ancestor is not None:
            ancestor.update_subtree_bounds()
            ancestor = ancestor.parent
        return node

    @staticmethod
    def _search_child(
        node: DistributedBinaryNode,
        key: int,
    ) -> DistributedBinaryNode | None:
        return node.left if key < node.key else node.right

    def _rotate_left(self, node: DistributedBinaryNode) -> None:
        """
        Perform a left rotation on the given node and update the subtree bounds.

        Parameters
        ----------
        node : DistributedBinaryNode
            The node to rotate left.
        """
        super()._rotate_left(node)
        self._update_rotated_bounds(node)

    def _rotate_right(self, node: DistributedBinaryNode) -> None:
        """
        Perform a right rotation on the given node and update the subtree bounds.

        Parameters
        ----------
        node : DistributedBinaryNode
            The node to rotate right.
        """
        super()._rotate_right(node)
        self._update_rotated_bounds(node)

    @staticmethod
    def _update_rotated_bounds(node: DistributedBinaryNode) -> None:
        """
        Refresh the bounds of a rotated node and of the node that replaced it.

        Parameters
        ----------
        node : DistributedBinaryNode
            The node that was rotated.
        """
        node.update_subtree_bounds()
        if node.parent is not None:
            node.parent.update_subtree_bounds()

    @staticmethod
    def _subtree_contains(node: DistributedBinaryNode, key: int) -> bool:
        """
        Return True if the key lies in the node's subtree key range.

        Parameters
        ----------
        node : DistributedBinaryNode
            The node whose subtree is to be checked.
        key : int
            The key to check.

        Returns
        -------
        bool
            True if the key lies in the node's subtree key range, False otherwise.
        """
        return node.smallest <= key <= node.largest

    def _step(
        self,
        node: DistributedBinaryNode,
        other: DistributedBinaryNode,
        lca: DistributedBinaryNode,
    ) -> None:
        """
        Perform a zig, zig-zig, or zig-zag step toward the LCA.

        Parameters
        ----------
        node : DistributedBinaryNode
            The node being moved.
        other : DistributedBinaryNode
            The other endpoint of the step.
        lca : DistributedBinaryNode
            The lowest common ancestor of the two nodes.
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

    def _rotate_up(self, node: DistributedBinaryNode) -> None:
        """
        Rotate node over its parent.

        Parameters
        ----------
        node : DistributedBinaryNode
            The node to rotate up.
        """
        if node.is_left_child:
            self._rotate_right(node.parent)
        else:
            self._rotate_left(node.parent)
