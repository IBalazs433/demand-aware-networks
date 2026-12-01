"""
Class representing a k-ary Search Tree with one identifier per node.    
"""

import random

from src.nodes import node
from ..nodes.kary_node import KAryNode


class KaryTree:
    """
    A class representing a k-ary Search Tree with one identifier per node. 

    After initialization, the k-ary Tree will have all the keys inserted
    and the access sequence processed. The k-ary Tree allows each node to 
    have up to k children.

    Parameters
    ----------
    node_keys : iterable of int
        Unique node identifiers, normally 1 through n.
    access_seq : iterable of int
        Accesses processed during initialization.
    k : int, default=3
        Maximum number of children per node.
    insertion_strategy : {"fixed", "random"}, default="random"
        Fixed construction uses ``tree_choice`` and ``split_choice``.
    seed : int or None
        Seed for random construction.
    tree_choice : list of list of tuple, optional
        The DP choices for fixed tree construction.
    split_choice : list of list of tuple, optional
        The DP split choices for fixed tree construction.

    Attributes
    ----------
    root : KaryNode or None
        The root node of the k-ary Tree.
    total_search_cost : int
        Cumulative number of nodes visited during all searches.
    cumulative_search_costs : list of int
        Cumulative search costs after each search.

    Notes
    -----
    For k=2, routing separators are still independent of the node key;
    this is not necessarily the same tree model as a binary search tree.
    """

    node_class = KAryNode

    def __init__(
        self,
        node_keys=(),
        access_seq=(),
        k=3,
        insertion_strategy="random",
        seed=None,
        tree_choice=None,
        split_choice=None,
    ):
        """
        Initialize the k-ary Search Tree with the given keys and access sequence.

        Parameters
        ----------
        node_keys : iterable of int
            The keys to be inserted into the k-ary Tree.
        access_seq : iterable of int
            The sequence of keys to access after insertion.
        k : int, default=3
            Maximum number of children per node.
        insertion_strategy : {"fixed", "random"}, default="random"
            The strategy for inserting keys into the k-ary Tree.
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
        self.k = k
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
        Build a fixed k-ary Search Tree using dynamic programming choices.

        Parameters
        ----------
        node_keys : list of int
            The keys to be inserted into the k-ary Tree.
        tree_choice : list of list of tuple
            The DP choices for fixed tree construction.
        split_choice : list of list of tuple
            The DP split choices for fixed tree construction.
        start : int
            The starting index of the current subtree.
        end : int
            The ending index of the current subtree.

        Returns
        -------
        KaryNode or None
            The root node of the constructed subtree, or None if the range is empty.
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
        self, node_keys, tree_choice, split_choice, start, end, count
    ):
        """
        Build a forest of subtrees for the fixed k-ary search tree.

        Parameters
        ----------
        node_keys : list of int
            The keys to be inserted into the k-ary search tree.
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
        list of KaryNode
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
        Build a random k-ary search tree from the given keys.

        Parameters
        ----------
        node_keys : list of int
            The keys to be inserted into the k-ary search tree.

        Returns
        -------
        KaryNode
            The root node of the constructed random k-ary search tree.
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
        bounds = [0, *cuts, len(keys)]
        return [keys[a:b] for a, b in zip(bounds, bounds[1:])]

    def _assign_routing_keys(self, node):
        """
        Assign routing keys to the given node based on its children's keys.

        Parameters
        ----------
        node : KaryNode
            The node to assign routing keys to.
        """
        routing_keys = []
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
    def _subtree_min(cls, node):
        """
        Find the minimum key in the subtree rooted at the given node.

        Parameters
        ----------
        node : KaryNode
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
        node : KaryNode
            The root node of the subtree.

        Returns
        -------
        int
            The maximum key in the subtree.
        """
        return max([node.key] + [cls._subtree_max(c) for c in node.children if c])

    def _search(self, key):
        """
        Search for a key in the k-ary Search Tree and update the search costs.

        Parameters
        ----------
        key : int
            The key to search for in the k-ary Search Tree.

        Returns
        -------
        KaryNode or None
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
