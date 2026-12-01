"""
Class representing a ternary tree node.
"""
from bisect import bisect_right

from .node import Node


class TernaryNode(Node):
    """
    Class representing a ternary tree node.

    Attributes
    ----------
    _key : int
        The identifier of the TernaryNode.
    parent : TernaryNode or None, default is None
        The parent of the TernaryNode.
    routing_keys : list[float]
        The routing keys for the TernaryNode.
    children : list TernaryNode or None, default is [None, None, None]
        The children of the TernaryNode.

    Properties
    ----------
    key
        The identifier of the TernaryNode.
    parent
        The parent of the TernaryNode.
    num_children
        The number of non-None children of the TernaryNode.
    is_full
        True if the TernaryNode has three children.
    is_leaf
        True if the TernaryNode has no children.
    child_index
        The index of this TernaryNode in its parent's children list, or None if it has no parent.

    Methods
    -------
    set_routing_keys(self, routing_keys)
        Set the routing keys for the TernaryNode.
    child_index_for(self, key)
        Return the index of the child for the given key.
    set_child(self, index, child)
        Set the child at the specified index.
    """

    def __init__(
        self,
        key: int,
        parent: "TernaryNode" | None = None,
        routing_keys: list[float] = [],
    ) -> None:
        """
        Initialize a new TernaryNode.
        """
        super().__init__(key, parent)
        self.set_routing_keys(routing_keys)
        self.children = [None, None, None]

    def __repr__(self) -> str:
        """
        Return a string representation of the TernaryNode.
        """
        return f"TernaryNode(key={self.key}, routing_keys={self.routing_keys})"

    @property
    def key(self) -> int:
        """
        Return the identifier of the TernaryNode.
        """
        return self._key

    @property
    def num_children(self) -> int:
        """
        Return the number of non-None children of the TernaryNode.
        """
        return sum(child is not None for child in self.children)

    @property
    def is_full(self) -> bool:
        """
        Return True if the TernaryNode has three children.
        """
        return self.num_children == 3

    @property
    def is_leaf(self) -> bool:
        """
        Return True if the TernaryNode has no children.
        """
        return self.num_children == 0

    @property
    def child_index(self) -> int | None:
        """
        Return the index of this TernaryNode in its parent's children list.
        Return None if the node has no parent.
        """
        if self.parent is None:
            return None
        return self.parent.children.index(self)

    def set_routing_keys(self, routing_keys: list[float]) -> None:
        """
        Set the routing keys for the TernaryNode.

        Parameters
        ----------
        routing_keys : list[float]
            The routing keys to be set for the TernaryNode.
        """
        self.routing_keys = sorted(float(key) for key in routing_keys)

    def child_index_for(self, key: int) -> int:
        """
        Return the index of the child that should be followed for the given key.

        Parameters
        ----------
        key : int
            The key to determine the child index for.

        Returns
        -------
        child_index : int
            The index of the child to follow.
        """
        return bisect_right(self.routing_keys, key)

    def set_child(
        self,
        index: int,
        child: "TernaryNode",
    ) -> None:
        """
        Set the child at the specified index.

        Parameters
        ----------
        index : int
            The index at which to set the child (0, 1, or 2).
        child : TernaryNode
            The child node to set at the specified index.
        """
        self.children[index] = child
        if child is not None:
            child.parent = self
