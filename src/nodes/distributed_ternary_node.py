"""
Class representing a node in a distributed ternary search tree network.
"""

from .distributed_states import NodeState
from .ternary_node import TernaryNode


class DistributedTernaryNode(TernaryNode):
    """
    Class representing a node in a distributed ternary search tree network.

    Attributes
    ----------
    _key : int
        The identifier of the node.
    routing_keys : list[float]
        The routing keys for the node.
    parent : DistributedTernaryNode | None, default is None
        The parent of the node.
    children : list[DistributedTernaryNode | None]
        The children of the node.
    state : NodeState
        The current state of the node.

    Properties
    ----------
    key
        The identifier of the node.
    num_children
        The number of non-None children of the node.
    is_full
        True if the node has three children.
    is_leaf
        True if the node has no children.
    child_index
        The index of this node in its parent's children list, or None if it has no parent.

    Methods
    -------
    set_routing_keys(self, routing_keys)
        Set the routing keys for the node.
    child_index_for(self, key)
        Return the index of the child for the given key.
    set_child(self, index, child)
        Set the child at the specified index.
    routes_to(self, key)
        Return True if routing from this node reaches the node with the given key.
    """

    def __init__(
        self,
        key: int,
        routing_keys: list[float] = []
    ) -> None:
        """
        Initialize a distributed ternary node with the given key and optional routing keys.

        Parameters
        ----------
        key : int
            The identifier of the node.
        routing_keys : list of float, optional
            The routing keys for the node.
        """
        super().__init__(key, routing_keys=routing_keys)

        self.state = NodeState.PASSIVE

    def routes_to(self, key: int) -> bool:
        """
        Return True if routing from this node reaches the node with the given key.

        Parameters
        ----------
        key : int
            The key of the target node.

        Returns
        -------
        bool
            True if routing from this node reaches the node with the given key, False otherwise.
        """
        current_node = self
        while current_node is not None:
            if current_node.key == key:
                return True
            current_node = current_node.children[current_node.child_index_for(key)]
        return False
