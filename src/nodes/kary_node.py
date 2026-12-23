"""Node with indexed child positions and ordered separators."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable

from .node import Node


class KAryNode(Node):
    """
    Represent a node with k indexed child positions and ordered routing
    keys.

    Parameters
    ----------
    key : int
        Fixed identifier of the node.
    k : int
        Maximum number of children per node. Must be at least two.
    parent : KAryNode | None, default=None
        Parent of the node, or None for a root.
    routing_keys : Iterable[float], default=()
        Routing elements to store in increasing order.

    Attributes
    ----------
    key : int
        Identifier checked before routing a search.
    parent : KAryNode or None
        Parent of the node, or None at the root.
    k : int
        Number of child positions.
    routing_keys : list of float
        Sorted separators. Equal separators represent empty intervals.
    children : list of KAryNode or None
        Child references in interval order. Empty positions contain None.

    Properties
    ----------
    num_children
        Count the occupied child positions.
    is_full
        Check whether all child positions are occupied.
    is_leaf
        Check whether the node is a leaf.
    child_index
        Locate this node in its parent's child list.

    Methods
    -------
    set_routing_keys(routing_keys)
        Sort and store at most k - 1 routing elements.
    child_index_for(key)
        Find the child position for a search key.
    set_child(index, child)
        Replace one child and update the affected parent references.

    Notes
    -----
    A complete routing array has k - 1 separators. Partial arrays are
    allowed during construction. A key equal to a separator is routed to its
    right.
    """

    def __init__(
        self,
        key: int,
        k: int,
        parent: KAryNode | None = None,
        routing_keys: Iterable[float] = (),
    ) -> None:
        """
        Initialize the KAryNode instance.
        """
        if k < 2:
            raise ValueError("k must be at least 2")
        super().__init__(key, parent)
        self.k = k
        self.children: list[KAryNode | None] = [None] * k
        self.set_routing_keys(routing_keys)

    def __repr__(self) -> str:
        """
        Return a string representation of the node.

        Returns
        -------
        str
            A description of the node.
        """
        return f"KAryNode(key={self.key}, routing_keys={self.routing_keys})"

    @property
    def num_children(self) -> int:
        """
        Count the occupied child positions.

        Returns
        -------
        int
            Number of children.
        """
        return sum(child is not None for child in self.children)

    @property
    def is_full(self) -> bool:
        """
        Check whether all child positions are occupied.

        Returns
        -------
        bool
            True if the node has k children.
        """
        return all(child is not None for child in self.children)

    @property
    def is_leaf(self) -> bool:
        """
        Check whether the node is a leaf.

        Returns
        -------
        bool
            True if every child position is empty.
        """
        return not any(child is not None for child in self.children)

    @property
    def child_index(self) -> int | None:
        """
        Locate this node in its parent's child list.

        Returns
        -------
        int | None
            Zero-based position, or None if the node has no parent.
        """
        if self.parent is None:
            return None
        return self.parent.children.index(self)

    def set_routing_keys(self, routing_keys: Iterable[float]) -> None:
        """
        Sort and store at most k - 1 routing elements.

        Parameters
        ----------
        routing_keys : Iterable[float]
            Routing elements to store in increasing order.

        Raises
        ------
        ValueError
            More than k - 1 routing elements were supplied.
        """
        keys = sorted(routing_keys)
        if len(keys) >= self.k:
            raise ValueError("Too many routing keys")
        self.routing_keys = keys

    def child_index_for(self, key: int) -> int:
        """
        Find the child position for a search key.

        Parameters
        ----------
        key : int
            Identifier to locate.

        Returns
        -------
        int
            Number of separators less than or equal to the key.
        """
        return bisect_right(self.routing_keys, key)

    def set_child(self, index: int, child: KAryNode | None) -> None:
        """
        Replace one child and update the affected parent references.

        Parameters
        ----------
        index : int
            Zero-based child position, from 0 to k - 1.
        child : KAryNode | None
            Child to attach, or None to clear the position.

        Raises
        ------
        IndexError
            The index is outside the child array.

        Notes
        -----
        When moving a child between parents, the caller must also replace the
        link from the old parent.
        """
        if not 0 <= index < self.k:
            raise IndexError("child index out of range")
        previous = self.children[index]
        if previous is not None and previous is not child and previous.parent is self:
            previous.parent = None
        self.children[index] = child
        if child is not None:
            child.parent = self
