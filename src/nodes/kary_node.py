"""
Class representing a k-ary tree node.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable

from .node import Node


class KAryNode(Node):
    """
    Class representing a node in a k-ary tree.

    Parameters
    ----------
    key : int
        The identifier of the node.
    k : int
        The maximum number of children the node can have.
    parent : KAryNode | None, default=None
        The parent of the node.
    routing_keys : Iterable[float], default=()
        The routing keys for the node.

    Attributes
    ----------
    _key : int
        The identifier of the node.
    k : int
        The maximum number of children the node can have.
    parent : KAryNode | None
        The parent of the KAryNode.
    routing_keys : list[float]
        The routing keys for the KAryNode.
    children : list[KAryNode | None]
        The children of the KAryNode.

    Properties
    ----------
    key : int
        The key of the KAryNode.
    parent : KAryNode | None
        The parent of the KAryNode.
    num_children : int
        The number of non-None children of the KAryNode.
    is_full : bool
        Whether the KAryNode has k children.
    is_leaf : bool
        Whether the KAryNode has no children.
    child_index : int | None
        The index of this KAryNode in its parent's children list.

    Methods
    -------
    set_routing_keys(routing_keys)
        Set the routing keys for the KAryNode.
    child_index_for(key)
        Return the index of the child for the given key.
    set_child(index, child)
        Set the child at the specified index.
    """

    def __init__(
        self,
        key: int,
        k: int,
        parent: KAryNode | None = None,
        routing_keys: Iterable[float] = (),
    ) -> None:
        """
        Initialize a new KAryNode.
        """
        if k < 1:
            raise ValueError("k must be at least 1")

        super().__init__(key, parent)
        self.k = k
        self.routing_keys: list[float] = []
        self.children: list[KAryNode | None] = [None] * k
        self.set_routing_keys(routing_keys)

    def __repr__(self) -> str:
        """
        Return a string representation of the KAryNode.
        """
        return f"KaryNode(key={self.key}, routing_keys={self.routing_keys})"

    @property
    def num_children(self) -> int:
        """
        Return the number of non-None children of the KAryNode.
        """
        return sum(child is not None for child in self.children)

    @property
    def is_full(self) -> bool:
        """
        Return True if the KAryNode has k children.
        """
        return self.num_children == self.k

    @property
    def is_leaf(self) -> bool:
        """
        Return True if the KAryNode has no children.
        """
        return self.num_children == 0

    @property
    def child_index(self) -> int | None:
        """
        Return the index of this KAryNode in its parent's children list.

        Returns None if the KAryNode has no parent.
        """
        if self.parent is None:
            return None
        return self.parent.children.index(self)

    def set_routing_keys(self, routing_keys: Iterable[float]) -> None:
        """
        Set the routing keys for the KAryNode.

        Parameters
        ----------
        routing_keys : Iterable[float]
            The routing keys to set.
        """
        self.routing_keys = sorted(routing_keys)

    def child_index_for(self, key: int) -> int:
        """
        Return the index of the child that should be followed for the given key.

        Parameters
        ----------
        key : int
            The key to determine the child index for.

        Returns
        -------
        int
            The index of the child to follow.
        """
        return bisect_right(self.routing_keys, key)

    def set_child(self, index: int, child: KAryNode | None) -> None:
        """
        Set the child at the specified index.

        Parameters
        ----------
        index : int
            The index at which to set the child (0 to k-1).
        child : KAryNode | None
            The child node to set at the specified index.
        """
        if not 0 <= index < self.k:
            raise IndexError("child index out of range")

        previous = self.children[index]
        if previous is not None and previous is not child and previous.parent is self:
            previous.parent = None

        self.children[index] = child
        if child is not None:
            child.parent = self
