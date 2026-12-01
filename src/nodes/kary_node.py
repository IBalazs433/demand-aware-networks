"""
Class representing a k-ary tree node.
"""
from bisect import bisect_right

from .node import Node

class KAryNode(Node):
    """
    Class representing a node in a k-ary tree.

    Attributes
    ----------
    _key : any
        The identifier of the node.
    k : int
        The maximum number of children the node can have.
    parent : KAryNode or None, default is None
        The parent of the KAryNode.
    routing_keys : list[float]
        The routing keys for the KAryNode.
    children : list of KAryNode or None, default is [None] * k
        The children of the KAryNode.

    Properties
    ----------
    key
        The identifier of the KAryNode.
    parent
        The parent of the KAryNode.
    num_children
        The number of non-None children of the KAryNode.
    is_full
        True if the KAryNode has k children.
    is_leaf
        True if the KAryNode has no children.
    child_index
        The index of this KAryNode in its parent's children list, or None if it has no parent.

    Methods
    -------
    set_routing_keys(self, routing_keys)
        Set the routing keys for the KAryNode.
    child_index_for(self, key)
        Return the index of the child for the given key.
    set_child(self, index, child)
        Set the child at the specified index.
    """

    def __init__(
        self, 
        key: int,
        k: int,
        parent: "KAryNode" | None = None,
        routing_keys: list[float] = []
    ) -> None:
        """
        Initialize a new KAryNode.
        """
        super().__init__(key, parent)
        self.k = k
        self.set_routing_keys(routing_keys)
        self.children = [None] * k

    def __repr__(self) -> str:
        """
        Return a string representation of the KAryNode.
        """
        return f"KaryNode(key={self.key}, routing_keys={self.routing_keys})"

    @property
    def key(self) -> int:
        """
        Return the identifier of the KAryNode.
        """
        return self._key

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
        Return None if the KAryNode has no parent.
        """
        if self.parent is None:
            return None
        return self.parent.children.index(self)

    def set_routing_keys(self, routing_keys: list[float]) -> None:
        """
        Set the routing keys for the KAryNode.

        Parameters
        ----------
        routing_keys : iterable of float
            The routing keys to be set for the node.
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

    def set_child(self, index: int, child: "KAryNode" | None) -> None:
        """
        Set the child at the specified index.

        Parameters
        ----------
        index : int
            The index at which to set the child (0 to k-1).
        child : KAryNode | None
            The child node to set at the specified index.
        """
        self.children[index] = child
        if child is not None:
            child.parent = self
