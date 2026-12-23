"""Distributed k-ary node with downward routing."""

from __future__ import annotations

from collections.abc import Iterable

from .distributed_states import NodeState
from .kary_node import KAryNode


class DistributedKAryNode(KAryNode):
    """
    Store an endpoint role alongside the routing array of a k-ary node.

    Parameters
    ----------
    key : int
        Unique identifier of the node.
    k : int
        Maximum number of children, at least two.
    routing_keys : Iterable[float], default=()
        Separators used to select child positions.

    Attributes
    ----------
    parent : DistributedKAryNode or None
        Parent reference, or None for a root.
    children : list of DistributedKAryNode or None
        Ordered child positions inherited from KAryNode.
    state : NodeState
        Endpoint role, initially passive.

    Methods
    -------
    routes_to(key)
        Determine whether the subtree contains an identifier.
    """

    def __init__(
        self, key: int, k: int, routing_keys: Iterable[float] = ()
    ) -> None:
        """Initialize a passive node with empty child positions."""
        super().__init__(key, k, routing_keys=routing_keys)
        self.state = NodeState.PASSIVE

    def __repr__(self) -> str:
        """Return the identifier and current routing array."""
        return f"DistributedKAryNode(key={self.key}, routing_keys={self.routing_keys})"

    def routes_to(self, key: float) -> bool:
        """
        Follow child links from this node without changing the topology.

        Parameters
        ----------
        key : float
            Identifier to locate.

        Returns
        -------
        bool
            True if the search encounters the identifier before an empty slot.

        Notes
        -----
        In a non-routing-based tree, a subtree can contain identifiers on
        both sides of an ancestor's key. Extrema alone cannot decide membership.
        """
        node = self
        while node is not None:
            if node.key == key:
                return True
            node = node.children[node.child_index_for(key)]
        return False
