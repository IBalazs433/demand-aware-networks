"""
Class representing a k-ary search tree.
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from typing import Literal

from ..nodes.kary_node import KAryNode


TreeChoice = tuple[int, int, int]
TreeChoices = list[list[TreeChoice | None]]
SplitChoice = list[list[list[int | None]]]


class KArySearchTree:
    """
    Class representing a k-ary search tree.

    After initialization, all keys will be inserted and the access sequence
    will be processed. Each node can have up to k children.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        Unique node identifiers.
    access_seq : Iterable[int], default=()
        Accesses processed during initialization.
    k : int, default=3
        Maximum number of children per node.
    insertion_strategy : Literal["fixed", "random"], default="random"
        Fixed construction uses tree and split choices from dynamic programming.
    seed : int | None, default=None
        Seed for random construction.
    tree_choice : TreeChoices | None, default=None
        Dynamic-programming choices for fixed construction.
    split_choice : SplitChoice | None, default=None
        Dynamic-programming split choices for fixed construction.

    Attributes
    ----------
    root : KAryNode | None
        The root node of the k-ary tree.
    k : int
        The maximum number of children per node.
    total_search_cost : int
        Cumulative number of nodes visited during all searches.
    cumulative_search_costs : list[int]
        Cumulative search costs after each search.

    Methods
    -------
    _build_fixed_tree(node_keys, tree_choice, split_choice, start, end)
        Build a fixed subtree using dynamic-programming choices.
    _build_forest(...)
        Build a fixed forest from a subtree interval.
    _build_random_tree(node_keys)
        Build a random k-ary tree.
    _partition_keys(keys, count)
        Partition keys into a requested number of groups.
    _assign_routing_keys(node)
        Assign routing separators from child subtrees.
    _search(key)
        Search for a key and update the search cost.

    Notes
    -----
    For k=2, routing separators remain independent of the node key and do
    not necessarily produce the same model as a binary search tree.
    """

    node_class: type[KAryNode] = KAryNode

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        access_seq: Iterable[int] = (),
        k: int = 3,
        insertion_strategy: Literal["fixed", "random"] = "random",
        seed: int | None = None,
        tree_choice: TreeChoices | None = None,
        split_choice: SplitChoice | None = None,
    ) -> None:
        """
        Initialize a new k-ary search tree.
        """
        node_keys_list: list[int] = sorted(list(node_keys))
        access_seq_list: list[int] = list(access_seq)

        if k < 1:
            raise ValueError("k must be at least 1")
        if insertion_strategy not in ("fixed", "random"):
            raise ValueError("insertion_strategy must be 'fixed' or 'random'")
        if insertion_strategy == "fixed":
            if tree_choice is None:
                raise ValueError("tree_choice is required for fixed construction")
            if split_choice is None:
                raise ValueError("split_choice is required for fixed construction")

        self.root: KAryNode | None = None
        self.k: int = k
        self.total_search_cost: int = 0
        self.cumulative_search_costs: list[int] = []

        self._rng: random.Random = random.Random(seed)

        if insertion_strategy == "fixed":
            self.root = self._build_fixed_tree(
                node_keys_list,
                tree_choice,
                split_choice,
                0,
                len(node_keys_list) - 1,
            )
        else:
            self.root = self._build_random_tree(node_keys_list)

        for key in access_seq_list:
            self._search(key)

    def _build_fixed_tree(
        self,
        node_keys: list[int],
        tree_choice: TreeChoices,
        split_choice: SplitChoice,
        start: int,
        end: int,
    ) -> KAryNode | None:
        """
        Build a fixed subtree using dynamic-programming choices.

        Parameters
        ----------
        node_keys : list[int]
            The keys in the current subtree range.
        tree_choice : TreeChoices
            Root and forest choices for fixed construction.
        split_choice : SplitChoice
            Split choices for fixed forest construction.
        start : int
            The starting key index.
        end : int
            The ending key index.

        Returns
        -------
        KAryNode | None
            The subtree root, or None for an empty range.
        """
        if start > end:
            return None
        
        root, left_count, right_count = tree_choice[start][end]
        node = self.node_class(node_keys[root], self.k)
        left_forest = self._build_forest(
            node_keys, tree_choice, split_choice,
            start, root - 1, left_count
        )
        right_forest = self._build_forest(
            node_keys, tree_choice, split_choice, 
            root + 1, end, right_count
        )

        for index, child in enumerate(left_forest):
            node.set_child(index, child)
        for index, child in enumerate(right_forest, self.k - len(right_forest)):
            node.set_child(index, child)

        self._assign_routing_keys(node)
        return node

    def _build_forest(
        self,
        node_keys: list[int],
        tree_choice: TreeChoices,
        split_choice: SplitChoice,
        start: int,
        end: int,
        count: int,
    ) -> list[KAryNode]:
        """
        Build the requested fixed forest by recursively splitting its range.

        Parameters
        ----------
        node_keys : list[int]
            The keys in the forest range.
        tree_choice : TreeChoices
            Root and forest choices for fixed construction.
        split_choice : SplitChoice
            Split choices for fixed forest construction.
        start : int
            The starting key index.
        end : int
            The ending key index.
        count : int
            The number of subtrees to build.

        Returns
        -------
        list[KAryNode]
            The roots of the constructed subtrees.
        """
        if count == 0:
            return []
        if count == 1:
            node = self._build_fixed_tree(
                node_keys, tree_choice, split_choice, start, end
            )
            return [] if node is None else [node]
        
        split = split_choice[start][end][count]
        return [
            self._build_fixed_tree(
                node_keys, tree_choice, split_choice, start, split
            ),
            *self._build_forest(
                node_keys, tree_choice, split_choice, split + 1, end, count - 1
            ),
        ]

    def _build_random_tree(self, node_keys: list[int]) -> KAryNode | None:
        """
        Build a random k-ary search tree from the given keys.

        Parameters
        ----------
        node_keys : list[int]
            The keys to insert below the root.

        Returns
        -------
        KAryNode | None
            The constructed root, or None for an empty key list.
        """
        if not node_keys:
            return None

        root = self._rng.choice(node_keys)
        node = self.node_class(root, self.k)
        left_keys = [key for key in node_keys if key < root]
        right_keys = [key for key in node_keys if key > root]
        left_counts = range(1, min(self.k, len(left_keys)) + 1) if left_keys else (0,)
        right_counts = range(1, min(self.k, len(right_keys)) + 1) if right_keys else (0,)
        allocations = [
            (left_count, right_count)
            for left_count in left_counts
            for right_count in right_counts
            if left_count + right_count <= self.k
        ]
        if not allocations:
            self._assign_routing_keys(node)
            return node

        left_count, right_count = self._rng.choice(allocations)
        for index, group in enumerate(self._partition_keys(left_keys, left_count)):
            node.set_child(index, self._build_random_tree(group))
        for index, group in enumerate(
            self._partition_keys(right_keys, right_count), self.k - right_count
        ):
            node.set_child(index, self._build_random_tree(group))
            
        self._assign_routing_keys(node)
        return node

    def _partition_keys(self, keys: list[int], count: int) -> list[list[int]]:
        """
        Partition keys into an approximately random set of groups.

        Parameters
        ----------
        keys : list[int]
            The keys to partition.
        count : int
            The number of groups to partition the keys into.

        Returns
        -------
        list[list[int]]
            The partitioned groups of keys.
        """
        if count < 0:
            raise ValueError("count must be non-negative")
        if count == 0:
            return []
        if count > len(keys):
            raise ValueError("count cannot exceed the number of keys")
        if count == 1:
            return [keys]
        
        cuts = sorted(self._rng.sample(range(1, len(keys)), count - 1))
        bounds = [0, *cuts, len(keys)]
        return [keys[a:b] for a, b in zip(bounds, bounds[1:])]

    def _assign_routing_keys(self, node: KAryNode) -> None:
        """
        Assign routing separators from the keys in adjacent child subtrees.

        Parameters
        ----------
        node : KAryNode
            The node to assign routing keys to.
        """
        routing_keys: list[float] = []
        for boundary in range(1, self.k):
            lower = [self._subtree_max(c) for c in node.children[:boundary] if c]
            upper = [self._subtree_min(c) for c in node.children[boundary:] if c]
            if all(node.key > key for key in lower) and all(node.key < key for key in upper):
                (upper if boundary == 1 else lower).append(node.key)
            if lower and upper:
                routing_keys.append((max(lower) + min(upper)) / 2)
            elif lower:
                routing_keys.append(max(lower) + 0.5)
            else:
                routing_keys.append(min(upper) - 0.5)
        node.set_routing_keys(routing_keys)

    @classmethod
    def _subtree_min(cls, node: KAryNode) -> int:
        """
        Find the minimum key in a subtree.

        Parameters
        ----------
        node : KAryNode
            The root node of the subtree.

        Returns
        -------
        int
            The minimum key in the subtree.
        """
        return min([node.key] + [cls._subtree_min(c) for c in node.children if c])

    @classmethod
    def _subtree_max(cls, node: KAryNode) -> int:
        """
        Find the maximum key in a subtree.

        Parameters
        ----------
        node : KAryNode
            The root node of the subtree.

        Returns
        -------
        int
            The maximum key in the subtree.
        """
        return max([node.key] + [cls._subtree_max(c) for c in node.children if c])

    def _search(self, key: int) -> KAryNode | None:
        """
        Search for a key and update the cumulative search cost.

        Parameters
        ----------
        key : int
            The key to search for.

        Returns
        -------
        KAryNode | None
            The node containing the key, or None if it is absent.
        """
        current_node = self.root
        cost = 0
        while current_node is not None:
            cost += 1
            if current_node.key == key:
                break
            current_node = current_node.children[
                current_node.child_index_for(key)
            ]
        self.total_search_cost += cost
        self.cumulative_search_costs.append(self.total_search_cost)
        return current_node
