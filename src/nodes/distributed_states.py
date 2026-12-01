"""
Class representing the possible states of a distributed node.
"""

from enum import Enum


class NodeState(Enum):
    PASSIVE = "passive"
    CLIMBING = "climbing"
    WAITING = "waiting"
    COMMUNICATING = "communicating"