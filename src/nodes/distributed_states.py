"""Endpoint roles in a synchronous round."""

from enum import Enum


class NodeState(Enum):
    """
    Describe the current role of a node in a paired request.

    Attributes
    ----------
    PASSIVE : NodeState
        No paired request. The node may still help another endpoint rotate.
    CLIMBING : NodeState
        A nonadjacent endpoint that can propose a restructuring step.
    WAITING : NodeState
        The LCA of a nonadjacent pair, waiting for the other endpoint.
    COMMUNICATING : NodeState
        An endpoint that completed communication during this round.
    """

    PASSIVE = "passive"
    CLIMBING = "climbing"
    WAITING = "waiting"
    COMMUNICATING = "communicating"
