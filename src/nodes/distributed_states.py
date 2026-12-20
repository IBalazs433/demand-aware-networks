"""
Enumerations for distributed node states.
"""

from enum import Enum


class NodeState(Enum):
    """
    Possible states of a node in a distributed network.

    Attributes
    ----------
    PASSIVE : NodeState
        The node is idle and not participating in an operation.
    CLIMBING : NodeState
        The node is moving toward a common ancestor.
    WAITING : NodeState
        The node is waiting for communication or synchronization.
    COMMUNICATING : NodeState
        The node is actively communicating with another node.
    """

    PASSIVE = "passive"
    CLIMBING = "climbing"
    WAITING = "waiting"
    COMMUNICATING = "communicating"
