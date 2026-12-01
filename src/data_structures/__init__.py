"""
Data structures module.

This module contains various data structures used in the project.
"""

from .bst import BinarySearchTree
from .optimal_bst import OptimalBinarySearchTree
from .splay_tree import SplayTree

from .ternary_tree import TernaryTree
from .optimal_ternary_tree import OptimalTernaryTree
from .ternary_splay_tree import TernarySplayTree

from .kary_tree import KaryTree
from .optimal_kary_tree import OptimalKaryTree
from .kary_splay_tree import KarySplayTree


__all__ = [
    "BinarySearchTree",
    "OptimalBinarySearchTree",
    "SplayTree",
    "TernaryTree",
    "OptimalTernaryTree",
    "TernarySplayTree",
    "KaryTree",
    "OptimalKaryTree",
    "KarySplayTree"
]
