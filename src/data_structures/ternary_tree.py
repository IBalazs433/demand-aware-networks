"""
Class representing a Ternary Search Tree (TST).
"""

import random

from ..nodes.ternary_node import TernaryNode


class TernaryTree:
    """
    A class representing a Ternary Search Tree (TST).

    After initialization, the TST will have all the keys inserted
    and the access sequence processed. The TST allows each node to 
    have up to three children: left, middle, and right.

    Parameters
    ----------
    node_keys : iterable of int
        The keys to be inserted into the TST.
    access_seq : iterable of int
            The sequence of keys to access after insertion.
    insertion_strategy : {"fixed", "random"}, default="random"
        The strategy for inserting keys into the TST.
    seed : int or None, optional
        The random seed used when insertion_strategy is "random".
    tree_choice : list of list of tuple, optional
        The DP choices for fixed tree construction.
    split_choice : list of list of tuple, optional
        The DP split choices for fixed tree construction.

    Attributes
    ----------
    root : TernaryNode or None
        The root node of the TST.
    total_search_cost : int
        Cumulative number of nodes visited during all searches.
    cumulative_search_costs : list of int
        Cumulative search costs after each search.
    """

    node_class = TernaryNode

    def __init__(
        self,
        node_keys=(),
        access_seq=(),
        insertion_strategy="random",
        seed=None,
        tree_choice=None,
        split_choice=None,
    ):
        """
        Initialize the Ternary Search Tree (TST) with the given keys and access sequence.

        Parameters
        ----------
        node_keys : iterable of int
            The keys to be inserted into the TST.
        access_seq : iterable of int
                The sequence of keys to access after insertion.
        insertion_strategy : {"fixed", "random"}, default="random"
            The strategy for inserting keys into the TST.
        seed : int or None, optional
            The random seed used when insertion_strategy is "random".
        tree_choice : list of list of tuple, optional
            The DP choices for fixed tree construction.
        split_choice : list of list of tuple, optional
            The DP split choices for fixed tree construction.
        """

        node_keys = sorted(list(node_keys))
        access_seq = list(access_seq)

        self.root = None
        self.total_search_cost = 0
        self.cumulative_search_costs = []

        self._rng = random.Random(seed)

        if insertion_strategy == "fixed":
            self.root = self._build_fixed_tree(
                node_keys, 
                tree_choice, 
                split_choice, 
                0, 
                len(node_keys) - 1
            )
        else:
            self.root = self._build_random_tree(node_keys)

        for key in access_seq:
            self._search(key)

    def _build_fixed_tree(self, node_keys, tree_choice, split_choice, start, end):
        """
        Build a fixed Ternary Search Tree (TST) using dynamic programming choices.

        Parameters
        ----------
        node_keys : list of int
            The keys to be inserted into the TST.
        tree_choice : list of list of tuple
            The DP choices for fixed tree construction.
        split_choice : list of list of tuple
            The DP split choices for fixed tree construction.
        start : int
            The starting index of the current subtree in node_keys.
        end : int
            The ending index of the current subtree in node_keys.

        Returns
        -------
        TernaryNode or None
            The root node of the constructed subtree, or None if the range is empty.
        """
        if start > end:
            return None

        root_index, left_count, right_count = tree_choice[start][end]
        node = self.node_class(node_keys[root_index])
        left_forest = self._build_forest(
            node_keys, tree_choice, split_choice,
            start, root_index - 1, left_count,
        )
        right_forest = self._build_forest(
            node_keys, tree_choice, split_choice,
            root_index + 1, end, right_count,
        )

        for index, child in enumerate(left_forest):
            node.set_child(index, child)
        for index, child in enumerate(right_forest):
            node.set_child(3 - len(right_forest) + index, child)

        self._assign_routing_keys(node)
        return node

    def _build_forest(
        self, node_keys, tree_choice, split_choice, start, end, count
    ):
        """
        Build a forest of subtrees for the fixed ternary search tree (TST).

        Parameters
        ----------
        node_keys : list of int
            The keys to be inserted into the TST.
        tree_choice : list of list of tuple
            The DP choices for fixed tree construction.
        split_choice : list of list of tuple
            The DP split choices for fixed tree construction.
        start : int
            The starting index of the current forest in node_keys.
        end : int
            The ending index of the current forest in node_keys.
        count : int
            The number of subtrees to construct in the forest.

        Returns
        -------
        list of TernaryNode
            The list of root nodes for the constructed subtrees.
        """
        if count == 0:
            return []
        if count == 1:
            return [
                self._build_fixed_tree(
                    node_keys, tree_choice, split_choice, start, end
                )
            ]

        split = split_choice[start][end][count]
        return [
            self._build_fixed_tree(
                node_keys, tree_choice, split_choice, start, split
            ),
            *self._build_forest(
                node_keys, tree_choice, split_choice, split + 1, end, count - 1
            ),
        ]

    def _build_random_tree(self, node_keys):
        """
        Build a random ternary search tree (TST) from the given keys.

        Parameters
        ----------
        node_keys : list of int
            The keys to be inserted into the TST.

        Returns
        -------
        TernaryNode or None
            The root node of the constructed random TST, or None if node_keys is empty.
        """
        if not node_keys:
            return None

        root_key = self._rng.choice(node_keys)
        node = self.node_class(root_key)
        left_keys = [key for key in node_keys if key < root_key]
        right_keys = [key for key in node_keys if key > root_key]
        left_counts = range(1, min(2, len(left_keys)) + 1) if left_keys else (0,)
        right_counts = range(1, min(2, len(right_keys)) + 1) if right_keys else (0,)
        allocations = [
            (left_count, right_count)
            for left_count in left_counts
            for right_count in right_counts
            if left_count + right_count <= 3
        ]
        if not allocations:
            self._assign_routing_keys(node)
            return node

        left_count, right_count = self._rng.choice(allocations)
        if left_count:
            for index, group in enumerate(
                self._partition_keys(left_keys, left_count)
            ):
                node.set_child(index, self._build_random_tree(group))

        if right_count:
            right_start = 3 - right_count
            for index, group in enumerate(
                self._partition_keys(right_keys, right_count)
            ):
                node.set_child(right_start + index, self._build_random_tree(group))

        self._assign_routing_keys(node)
        return node

    def _partition_keys(self, keys, count):
        """
        Partition the given keys into the specified number of groups.

        Parameters
        ----------
        keys : list of int
            The keys to be partitioned.
        count : int
            The number of groups to partition the keys into.

        Returns
        -------
        list of list of int
            The partitioned groups of keys.
        """
        if count == 0:
            return []

        if count == 1:
            return [keys]

        cuts = sorted(self._rng.sample(range(1, len(keys)), count - 1))
        boundaries = [0, *cuts, len(keys)]
        return [keys[a:b] for a, b in zip(boundaries, boundaries[1:])]

    @classmethod
    def _assign_routing_keys(cls, node):
        """
        Assign routing keys to the given node based on its children's keys.

        Parameters
        ----------
        node : TernaryNode
            The node to assign routing keys to.
        """
        routing_keys = []
        for boundary in (1, 2):
            lower_keys = [
                cls._subtree_max(child)
                for child in node.children[:boundary]
                if child is not None
            ]
            upper_keys = [
                cls._subtree_min(child)
                for child in node.children[boundary:]
                if child is not None
            ]

            # The node's own key only shapes a boundary it lies next to.
            fits_above = all(node.key > key for key in lower_keys)
            fits_below = all(node.key < key for key in upper_keys)
            if fits_above and fits_below:
                if boundary == 1:
                    upper_keys.append(node.key)
                else:
                    lower_keys.append(node.key)

            if lower_keys and upper_keys:
                lower = max(lower_keys)
                upper = min(upper_keys)
                routing_keys.append((lower + upper) / 2.0)
            elif lower_keys:
                routing_keys.append(max(lower_keys) + 0.5)
            else:
                routing_keys.append(min(upper_keys) - 0.5)

        node.set_routing_keys(routing_keys)

    @classmethod
    def _subtree_min(cls, node):
        """
        Find the minimum key in the subtree rooted at the given node.

        Parameters
        ----------
        node : TernaryNode
            The root node of the subtree.

        Returns
        -------
        int
            The minimum key in the subtree.
        """
        return min([node.key] + [cls._subtree_min(c) for c in node.children if c])

    @classmethod
    def _subtree_max(cls, node):
        """
        Find the maximum key in the subtree rooted at the given node.

        Parameters
        ----------
        node : TernaryNode
            The root node of the subtree.

        Returns
        -------
        int
            The maximum key in the subtree.
        """
        return max([node.key] + [cls._subtree_max(c) for c in node.children if c])

    def _search(self, key):
        """
        Search for a key in the ternary search tree (TST) and update the search costs.

        Parameters
        ----------
        key : int
            The key to search for in the TST.

        Returns
        -------
        TernaryNode or None
            The node containing the key if found, otherwise None.

        Notes
        -----
        The search cost is defined as the number of nodes visited during the search.
        The cumulative search cost is updated after each search.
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
