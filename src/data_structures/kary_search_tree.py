"""Class representing a k-ary search tree."""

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
    Construct a k-ary search tree and process the access sequence in order.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        Distinct identifiers from 0 to n - 1.
    access_seq : Iterable[int], default=()
        Sequence of accesses to existing identifiers.
    k : int, default=3
        Maximum number of children per node. Must be at least two.
    insertion_strategy : Literal['fixed', 'random'], default='random'
        Use random partitions or reconstruct the tree from fixed choices.
    seed : int | None, default=None
        Seed for the local random number generator.
    tree_choice : TreeChoices | None, default=None
        Root indices and child counts for fixed construction.
    split_choice : SplitChoice | None, default=None
        Forest split points for fixed construction.

    Attributes
    ----------
    root : KAryNode or None
        Root of the current tree, or None for an empty tree.
    k : int
        Maximum number of children per node.
    num_accesses : int
        Number of searches, including unsuccessful searches.
    total_restructuring_cost : int
        Total rotation units, zero for static trees.
    total_access_cost : int
        Search cost plus restructuring cost, excluding construction.
    cumulative_restructuring_costs : list[int]
        Running rotation units after each access.
    cumulative_access_costs : list[int]
        Running total access costs, computed on demand.
    average_search_cost, average_restructuring_cost, average_access_cost : float
        Corresponding totals per access, or zero for an empty sequence.
    total_search_cost : int
        Total number of nodes visited during all searches.
    cumulative_search_costs : list of int
        Running total of visited nodes after each access.

    Methods
    -------
    _build_fixed_tree(node_keys, tree_choice, split_choice, start, end)
        Reconstruct a tree from the optimal choices for an interval.
    _build_forest(node_keys, tree_choice, split_choice, start, end, count)
        Expand forest splits iteratively and assign routing keys from the
        leaves upwards.
    _build_random_tree(node_keys)
        Choose a random root and recursively partition the remaining keys.
    _partition_keys(keys, count)
        Choose random cut positions between consecutive keys.
    _assign_routing_keys(node)
        Set each separator to the first integer after the preceding occupied
        range.
    _subtree_min()
        Follow the first occupied child at each level.
    _subtree_max()
        Follow the last occupied child at each level.
    _search(key)
        Follow routing keys and record the number of visited nodes.

    Notes
    -----
    Random construction chooses a root and a feasible pair of left and right
    child counts. Each side is split into consecutive groups. Fixed
    construction uses the supplied dynamic programming tables.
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
        Initialize the KArySearchTree instance.
        """
        node_keys_list = sorted(node_keys)

        if k < 2:
            raise ValueError("k must be at least 2")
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
        self.total_restructuring_cost: int = 0
        self.cumulative_restructuring_costs: list[int] = []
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

        for key in access_seq:
            self._search(key)

    @property
    def num_accesses(self) -> int:
        """Number of processed accesses."""
        return len(self.cumulative_search_costs)

    @property
    def total_access_cost(self) -> int:
        """Sum of visited nodes and rotation units."""
        return self.total_search_cost + self.total_restructuring_cost

    @property
    def cumulative_access_costs(self) -> list[int]:
        """Return a new list of cumulative access costs."""
        return [
            search + restructuring
            for search, restructuring in zip(
                self.cumulative_search_costs, self.cumulative_restructuring_costs
            )
        ]

    @property
    def average_search_cost(self) -> float:
        """Mean number of nodes visited per access."""
        return self.total_search_cost / self.num_accesses if self.num_accesses else 0.0

    @property
    def average_restructuring_cost(self) -> float:
        """Mean number of rotation units per access."""
        if not self.num_accesses:
            return 0.0
        return self.total_restructuring_cost / self.num_accesses

    @property
    def average_access_cost(self) -> float:
        """Mean combined cost per access."""
        return self.total_access_cost / self.num_accesses if self.num_accesses else 0.0

    def _build_fixed_tree(
        self, node_keys: list[int], tree_choice: TreeChoices,
        split_choice: SplitChoice, start: int, end: int,
    ) -> KAryNode | None:
        """
        Reconstruct a tree from the optimal choices for an interval.

        Parameters
        ----------
        node_keys : list[int]
            Sorted identifiers used for construction.
        tree_choice : TreeChoices
            Root indices and child counts for fixed construction.
        split_choice : SplitChoice
            Forest split points for fixed construction.
        start : int
            First index of the interval, inclusive.
        end : int
            Last index of the interval, inclusive.

        Returns
        -------
        KAryNode | None
            Root of the reconstructed tree, or None for an empty interval.
        """
        if start > end:
            return None
        return self._build_forest(
            node_keys, tree_choice, split_choice, start, end, 1
        )[0]

    def _build_forest(
        self, node_keys: list[int], tree_choice: TreeChoices,
        split_choice: SplitChoice, start: int, end: int, count: int,
    ) -> list[KAryNode]:
        """
        Expand forest splits iteratively and assign routing keys from the leaves
        upwards.

        Parameters
        ----------
        node_keys : list[int]
            Sorted identifiers used for construction.
        tree_choice : TreeChoices
            Root indices and child counts for fixed construction.
        split_choice : SplitChoice
            Forest split points for fixed construction.
        start : int
            First index of the interval, inclusive.
        end : int
            Last index of the interval, inclusive.
        count : int
            Number of trees in the forest.

        Returns
        -------
        list[KAryNode]
            Roots of the reconstructed trees in interval order.
        """
        roots = []
        nodes = []
        stack = [(start, end, count, None, 0)]
        while stack:
            i, j, t, parent, slot = stack.pop()
            if t == 0:
                if i <= j:
                    raise ValueError("Nonempty forest with zero roots")
                continue
            if t > 1:
                split = split_choice[i][j][t]
                if split is None:
                    raise ValueError("Missing forest split")
                stack.append((split + 1, j, t - 1, parent, slot + 1))
                j = split
            r, left, right = tree_choice[i][j]
            node = self.node_class(node_keys[r], self.k)
            nodes.append(node)
            if parent is None:
                roots.append(node)
            else:
                parent.set_child(slot, node)
            stack.append((r + 1, j, right, node, self.k - right))
            stack.append((i, r - 1, left, node, 0))
        for node in reversed(nodes):
            self._assign_routing_keys(node)
        return roots

    def _build_random_tree(self, node_keys: list[int]) -> KAryNode | None:
        """
        Choose a random root and recursively partition the remaining keys.

        Parameters
        ----------
        node_keys : list[int]
            Sorted identifiers used for construction.

        Returns
        -------
        KAryNode | None
            Root of the random tree, or None for an empty input.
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
            raise ValueError("No feasible child allocation")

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
        Choose random cut positions between consecutive keys.

        Parameters
        ----------
        keys : list[int]
            Sorted identifiers on one side of the root.
        count : int
            Number of consecutive groups to form.

        Returns
        -------
        list[list[int]]
            Consecutive groups in their original order, or an empty list for
            zero groups.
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
        Set each separator to the first integer after the preceding occupied
        range.

        Parameters
        ----------
        node : KAryNode
            Root of the subtree to inspect.

        Notes
        -----
        Before the first occupied child, use the subtree minimum. Repeat the
        previous boundary for empty positions.
        """
        lower = self._subtree_min(node)
        keys = []
        for child in node.children[:-1]:
            if child is not None:
                lower = self._subtree_max(child) + 1
            keys.append(lower)
        node.set_routing_keys(keys)

    @staticmethod
    def _subtree_min(node: KAryNode) -> int:
        """
        Follow the first occupied child at each level.

        Parameters
        ----------
        node : KAryNode
            Root of the subtree to inspect.

        Returns
        -------
        int
            Smallest identifier in the subtree, including its root.
        """
        result = node.key
        while node is not None:
            result = min(result, node.key)
            node = next((c for c in node.children if c is not None), None)
        return result

    @staticmethod
    def _subtree_max(node: KAryNode) -> int:
        """
        Follow the last occupied child at each level.

        Parameters
        ----------
        node : KAryNode
            Root of the subtree to inspect.

        Returns
        -------
        int
            Largest identifier in the subtree, including its root.
        """
        result = node.key
        while node is not None:
            result = max(result, node.key)
            node = next((c for c in reversed(node.children) if c is not None), None)
        return result

    def _search(self, key: int) -> KAryNode | None:
        """
        Follow routing keys and record the number of visited nodes.

        Parameters
        ----------
        key : int
            Identifier to locate.

        Returns
        -------
        KAryNode | None
            The matching node, or None if the search reaches an empty position.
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
        self.cumulative_restructuring_costs.append(self.total_restructuring_cost)
        return current_node
