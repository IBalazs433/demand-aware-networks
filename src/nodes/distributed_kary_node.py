"""
Class representing a distributed k-ary node with a distributed request state.
"""

from __future__ import annotations

from collections.abc import Iterable

from .distributed_states import NodeState
from .kary_node import KAryNode


class DistributedKAryNode(KAryNode):
    """
    Class representing a distributed k-ary node with a distributed request state.

    Parameters
    ----------
    key : int
        The identifier of the node.
    k : int
        The maximum number of children the node can have.
    routing_keys : Iterable[float], default=()
        The routing keys for the node.

    Attributes
    ----------
    _key : int
        The identifier of the node.
    k : int
        The maximum number of children the node can have.
    routing_keys : list[float]
        The routing keys for the node.
    parent : DistributedKAryNode | None
        The parent of the node.
    children : list[DistributedKAryNode | None]
        The children of the node.
    state : NodeState
        The current state of the node.

    Properties
    ----------
    key : int
        The key of the node.
    parent : DistributedKAryNode | None
        The parent of the node.
    num_children : int
        The number of non-None children of the node.
    is_full : bool
        Whether the node has k children.
    is_leaf : bool
        Whether the node has no children.
    child_index : int | None
        The index of this node in its parent's children list.

    Methods
    -------
    set_routing_keys(routing_keys)
        Set the routing keys for the node.
    child_index_for(key)
        Return the index of the child for the given key.
    set_child(index, child)
        Set the child at the specified index.
    routes_to(key)
        Return True if routing from this node reaches the node with the given key.
    """

    def __init__(
        self,
        key: int,
        k: int,
        routing_keys: Iterable[float] = (),
    ) -> None:
        """
        Initialize a new distributed k-ary node.
        """
        super().__init__(key, k, routing_keys=routing_keys)
        self.children: list[DistributedKAryNode | None] = [None] * k
        self.state: NodeState = NodeState.PASSIVE

    def __repr__(self) -> str:
        """
        Return a string representation of the node.
        """
        return (
            f"DistributedKAryNode(key={self.key}, "
            f"routing_keys={self.routing_keys})"
        )

    def routes_to(self, key: float) -> bool:
        """
        Return True if routing from this node reaches the node with the given key.

        Parameters
        ----------
        key : float
            The key to check routing for.

        Returns
        -------
        bool
            True if routing from this node reaches the node with the given key, False otherwise.
        """
        current_node: DistributedKAryNode | None = self
        while current_node is not None:
            if current_node.key == key:
                return True
            current_node = current_node.children[current_node.child_index_for(key)]
        return False
