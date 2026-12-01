"""
Class representing a Ternary Splay Tree. A self-adjusting Ternary Search Tree (TST)
splays the last accessed node to the root.
"""

from bisect import bisect_right

from .ternary_tree import TernaryTree


class TernarySplayTree(TernaryTree):
    """
    Class representing a Ternary Splay Tree, a self-adjusting Ternary Search Tree (TST), 
    that splays the last accessed node to the root.

    After initialization, the Ternary Splay Tree will have all the keys inserted and 
    the access sequence processed.


    Parameters
    ----------
    node_keys : iterable of int
        The keys to initialize the tree with.
    access_seq : iterable of int
        The sequence of keys to access.
    insertion_strategy : {"fixed", "random"}, default="random"
        The strategy for inserting keys into the ternary splay tree.
    seed : int or None, optional
        The random seed used when insertion_strategy is "random".
    tree_choice : list of list of tuple, optional
        The DP choices for fixed tree construction.
    split_choice : list of list of tuple, optional
        The DP split choices for fixed tree construction.
    
    Attributes
    ----------
    root : TernaryNode or None
        The root node of the ternary splay tree.
    total_search_cost : int
        The cumulative cost of all searches performed on the tree.
    cumulative_search_costs : list of int
        The list of cumulative search costs after each search.
    total_rotations : int
        Total number of local semi-splay and three-splay rebuilds.
    cumulative_rotations : list of int
        Cumulative number of local rebuilds after each completed search.

    Notes
    -----
    A search is completed before the last visited node is splayed to the root.
    This also applies when the key is absent. Splaying repeatedly rebuilds a
    two-node or three-node portion of the search path, redistributing routing
    keys and child subtrees. 
    """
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
        Initialize the ternary splay tree with the given keys and access sequence.

        Parameters
        ----------
        node_keys : iterable of int
            The keys to initialize the tree with.
        access_seq : iterable of int
            The sequence of keys to access.
        insertion_strategy : {"fixed", "random"}, default="random"
            The strategy for inserting keys into the ternary splay tree.
        seed : int or None, optional
            The random seed used when insertion_strategy is "random".
        tree_choice : list of list of tuple, optional
            The DP choices for fixed tree construction.
        split_choice : list of list of tuple, optional
            The DP split choices for fixed tree construction.
        """
        self.total_rotations = 0
        self.cumulative_rotations = []
        
        super().__init__(
            node_keys=node_keys,
            insertion_strategy=insertion_strategy,
            access_seq=access_seq,
            seed=seed,
            tree_choice=tree_choice,
            split_choice=split_choice,
        )

    def _search(self, key):
        """
        Search for a key, then splay the last visited node to the root.

        Parameters
        ----------
        key : int
            The key to search for in the ternary splay tree.

        Returns
        -------
        TernaryNode
            The last node visited. If the key is absent, this node does not
            contain the requested key.

        Notes
        -----
        The search cost is the number of nodes visited before splaying.
        """
        current_node = self.root
        last_accessed = None
        cost = 0

        while current_node:
            cost += 1
            last_accessed = current_node
            if current_node.key == key:
                break
            current_node = current_node.children[
                current_node.child_index_for(key)
            ]

        self._splay(last_accessed)

        self.total_search_cost += cost
        self.cumulative_search_costs.append(self.total_search_cost)
        self.cumulative_rotations.append(self.total_rotations)
        return last_accessed

    def _splay(self, node):
        """
        Splay the given node to the root of the ternary splay tree.

        Parameters
        ----------
        node : TernaryNode
            The non-None node to splay to the root.
        """
        while node.parent is not None:
            if node.parent.parent is None:
                self._three_semi_splay(node)
            else:
                self._three_splay(node)

    def _three_semi_splay(self, node):
        """
        Rebuild the node and its parent with the node above its parent.

        Parameters
        ----------
        node : TernaryNode
            The node to semi-splay; its parent must be the tree root.
        """
        parent = node.parent
        keys = self._merged_keys(parent, node)
        leaves = self._merged_children(parent, node)

        # The parent takes two consecutive elements covering its identifier.
        start = self._window_start(keys, parent.key)
        spec = (
            node,
            keys[:start] + keys[start + 2:],
            {start: (parent, keys[start:start + 2], {})},
        )

        self._rebuild(parent, spec, leaves)
        self.total_rotations += 1

    def _three_splay(self, node):
        """
        Rebuild the node, parent and grandparent with the node at the top.

        Parameters
        ----------
        node : TernaryNode
            The node to splay; it must have a parent and grandparent.

        Notes
        -----
        With X the grandparent and Y the parent, the case is distant when X and
        Y can each take their two covering elements with a remaining element
        of the merged array between them, and close otherwise.
        """
        parent = node.parent
        grandparent = parent.parent
        keys = self._merged_keys(grandparent, parent, node)
        leaves = self._merged_children(grandparent, parent, node)

        spec = self._distant_spec(node, parent, grandparent, keys)
        if spec is None:
            spec = self._close_spec(node, parent, grandparent, keys)

        self._rebuild(grandparent, spec, leaves)
        self.total_rotations += 2

    @classmethod
    def _distant_spec(cls, node, parent, grandparent, keys):
        """
        Determine the distant specification for the three-splay operation.

        Parameters
        ----------
        node : TernaryNode
            The node to splay.
        parent : TernaryNode
            The parent of the node.
        grandparent : TernaryNode
            The grandparent of the node.
        keys : list
            The merged keys of the grandparent, parent, and node.

        Returns
        -------
        tuple or None
            The distant specification if applicable, otherwise None.
        """
        x_start = cls._window_start(keys, grandparent.key)
        y_start = cls._window_start(keys, parent.key)
        taken = {x_start, x_start + 1, y_start, y_start + 1}
        node_keys = [key for i, key in enumerate(keys) if i not in taken]
        x_slot = sum(i < x_start for i in range(6) if i not in taken)
        y_slot = sum(i < y_start for i in range(6) if i not in taken)

        if len(taken) != 4 or x_slot == y_slot:
            return None

        return (
            node,
            node_keys,
            {
                x_slot: (grandparent, keys[x_start:x_start + 2], {}),
                y_slot: (parent, keys[y_start:y_start + 2], {}),
            },
        )

    @staticmethod
    def _close_spec(node, parent, grandparent, keys):
        """
        Determine the close specification for the three-splay operation.

        Parameters
        ----------
        node : TernaryNode
            The node to splay.
        parent : TernaryNode
            The parent of the node.
        grandparent : TernaryNode
            The grandparent of the node.
        keys : list
            The merged keys of the grandparent, parent, and node.

        Returns
        -------
        tuple
            The close specification.
        """
        for x_start in range(5):
            x_keys = keys[x_start:x_start + 2]
            rest = keys[:x_start] + keys[x_start + 2:]
            for block in range(3):
                y_keys = rest[block:block + 2]
                node_keys = rest[:block] + rest[block + 2:]
                offset = x_start - block
                if (
                    0 <= offset <= 2
                    and bisect_right(node_keys, parent.key) == block
                    and bisect_right(node_keys, grandparent.key) == block
                    and bisect_right(y_keys, grandparent.key) == offset
                ):
                    return (
                        node,
                        node_keys,
                        {block: (parent, y_keys, {offset: (grandparent, x_keys, {})})},
                    )

    @staticmethod
    def _window_start(keys, key):
        """
        Determine the start index of the two consecutive elements covering a key.

        Parameters
        ----------
        keys : list
            The list of keys.
        key : comparable
            The key to locate.

        Returns
        -------
        int
            The start index of the two consecutive elements covering the key.
        """
        return min(max(bisect_right(keys, key) - 1, 0), len(keys) - 2)

    @staticmethod
    def _merged_keys(*chain):
        """
        Determine the merged routing keys for a parent-child chain.

        Parameters
        ----------
        *chain : Node
            The nodes forming the parent-child chain, starting from the top.

        Returns
        -------
        list
            The merged routing keys of the chain.
        """
        top = chain[0]
        if len(chain) == 1:
            return list(top.routing_keys)

        slot = chain[1].child_index
        return (
            top.routing_keys[:slot]
            + TernarySplayTree._merged_keys(*chain[1:])
            + top.routing_keys[slot:]
        )

    @staticmethod
    def _merged_children(*chain):
        """
        Determine the merged children for a parent-child chain.

        Parameters
        ----------
        *chain : TernaryNode
            The nodes forming the parent-child chain, starting from the top.

        Returns
        -------
        list
            The merged children of the chain.
        """
        top = chain[0]
        if len(chain) == 1:
            return list(top.children)

        slot = chain[1].child_index
        return (
            top.children[:slot]
            + TernarySplayTree._merged_children(*chain[1:])
            + top.children[slot + 1:]
        )

    def _rebuild(self, old_top, spec, leaves):
        """
        Replace old_top's subtree by the layout in spec.

        Parameters
        ----------
        old_top : TernaryNode
            The root of the subtree to be replaced.
        spec : tuple
            The specification for the new subtree layout.
        leaves : iterator
            An iterator over the leaf nodes to be used in the new subtree.
        """
        external_parent = old_top.parent
        slot = old_top.child_index
        new_top = self._assemble(spec, iter(leaves), external_parent)

        if external_parent is None:
            self.root = new_top
        else:
            external_parent.children[slot] = new_top

    @staticmethod
    def _assemble(spec, leaves, parent):
        """
        Build a subtree according to the specification.

        Parameters
        ----------
        spec : tuple
            A tuple containing the node, its routing keys, and a dictionary mapping child slots to their specifications.
        leaves : iterator
            An iterator over the leaf nodes to be used for unspecified child slots.
        parent : TernaryNode
            The parent of the node being assembled.

        Returns
        -------
        TernaryNode
            The root of the assembled subtree.
        """
        node, routing_keys, slots = spec
        node.set_routing_keys(routing_keys)
        node.parent = parent
        node.children = [
            TernarySplayTree._assemble(slots[slot], leaves, node)
            if slot in slots else next(leaves)
            for slot in range(3)
        ]
        for child in node.children:
            if child is not None:
                child.parent = node
        return node
