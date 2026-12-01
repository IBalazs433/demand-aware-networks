"""
Class representing a k-ary Splay Tree. A self-adjusting k-ary Search Tree
splays the last accessed node to the root.
"""

from bisect import bisect_right

from .kary_tree import KaryTree


class KarySplayTree(KaryTree):
    """
    Class representing a k-ary Splay Tree, a self-adjusting k-ary Search Tree (KST), 
    that splays the last accessed node to the root.

    After initialization, the k-ary Splay Tree will have all the keys inserted and 
    the access sequence processed.


    Parameters
    ----------
    node_keys : iterable of int
        The keys to initialize the tree with.
    access_seq : iterable of int
        The sequence of keys to access.
    k : int, default=3
        Maximum number of children per node.
    insertion_strategy : {"fixed", "random"}, default="random"
        The strategy for inserting keys into the k-ary splay tree.
    seed : int or None, optional
        The random seed used when insertion_strategy is "random".
    tree_choice : list of list of tuple, optional
        The DP choices for fixed tree construction.
    split_choice : list of list of tuple, optional
        The DP split choices for fixed tree construction.
    
    Attributes
    ----------
    root : KaryNode or None
        The root node of the k-ary splay tree.
    total_search_cost : int
        The cumulative cost of all searches performed on the tree.
    cumulative_search_costs : list of int
        The list of cumulative search costs after each search.
    total_rotations : int
        Total number of local semi-splay and k-splay rebuilds.
    cumulative_rotations : list of int
        Cumulative number of local rebuilds after each completed search.

    Notes
    -----
    A search is completed before the last visited node is splayed to the root.
    This also applies when the key is absent. Splaying repeatedly rebuilds from 
    two-node to k-node portion of the search path, redistributing routing
    keys and child subtrees.
    """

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
        Initialize the k-ary splay tree with the given keys and access sequence.

        Parameters
        ----------
        node_keys : iterable of int
            The keys to initialize the tree with.
        access_seq : iterable of int
            The sequence of keys to access.
        k : int, default=3
            Maximum number of children per node.
        insertion_strategy : {"fixed", "random"}, default="random"
            The strategy for inserting keys into the k-ary splay tree.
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
            node_keys = node_keys, 
            access_seq = access_seq, 
            k=k, 
            insertion_strategy=insertion_strategy,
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
            The key to search for in the k-ary splay tree.

        Returns
        -------
        KaryNode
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
        Splay the given node to the root of the k-ary splay tree.

        Parameters
        ----------
        node : KaryNode
            The non-None node to splay to the root.
        """
        while node.parent is not None:
            if node.parent.parent is None:
                self._k_semi_splay(node)
            else:
                self._k_splay(node)

    def _k_semi_splay(self, node):
        """
        Rebuild the node and its parent with the node above its parent.

        Parameters
        ----------
        node : KaryNode
            The node to semi-splay; its parent must be the tree root.
        """
        parent = node.parent
        keys = self._merged_keys(parent, node)
        leaves = self._merged_children(parent, node)

        # The parent takes k-1 consecutive elements covering its identifier.
        width = self.k - 1
        start = self._window_start(keys, parent.key)
        spec = (
            node,
            keys[:start] + keys[start + width:],
            {start: (parent, keys[start:start + width], {})},
        )

        self._rebuild(parent, spec, leaves)
        self.total_rotations += 1

    def _k_splay(self, node):
        """
        Rebuild the node, parent and grandparent with the node at the top.

        Parameters
        ----------
        node : KaryNode
            The node to splay; it must have a parent and grandparent.

        Notes
        -----
        With X the grandparent and Y the parent, the case is distant when X and
        Y can each take their k-1 covering elements with a remaining element
        of the merged array between them, and close otherwise for the k-splay operation.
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

    def _distant_spec(self, node, parent, grandparent, keys):
        """
        Determine the distant specification for the k-splay operation.

        Parameters
        ----------
        node : KaryNode
            The node to splay.
        parent : KaryNode
            The parent of the node.
        grandparent : KaryNode
            The grandparent of the node.
        keys : list
            The merged keys of the grandparent, parent, and node.

        Returns
        -------
        tuple or None
            The distant specification if applicable, otherwise None.
        """
        width = self.k - 1
        x_start = self._window_start(keys, grandparent.key)
        y_start = self._window_start(keys, parent.key)
        taken = set(range(x_start, x_start + width)) | set(range(y_start, y_start + width))
        node_keys = [key for i, key in enumerate(keys) if i not in taken]
        x_slot = sum(i < x_start for i in range(len(keys)) if i not in taken)
        y_slot = sum(i < y_start for i in range(len(keys)) if i not in taken)

        if len(taken) != 2 * width or x_slot == y_slot:
            return None
        
        return (
            node, node_keys,
            {
                x_slot: (grandparent, keys[x_start:x_start + width], {}),
                y_slot: (parent, keys[y_start:y_start + width], {}),
            },
        )

    def _close_spec(self, node, parent, grandparent, keys):
        """
        Determine the close specification for the k-splay operation.

        Parameters
        ----------
        node : KaryNode
            The node to splay.
        parent : KaryNode
            The parent of the node.
        grandparent : KaryNode
            The grandparent of the node.
        keys : list
            The merged keys of the grandparent, parent, and node.

        Returns
        -------
        tuple
            The close specification.
        """
        width = self.k - 1
        for x_start in range(len(keys) - width + 1):
            x_keys = keys[x_start:x_start + width]
            rest = keys[:x_start] + keys[x_start + width:]
            for block in range(len(rest) - width + 1):
                y_keys = rest[block:block + width]
                node_keys = rest[:block] + rest[block + width:]
                offset = x_start - block
                if (
                    0 <= offset <= width
                    and bisect_right(node_keys, parent.key) == block
                    and bisect_right(node_keys, grandparent.key) == block
                    and bisect_right(y_keys, grandparent.key) == offset
                ):
                    return (
                        node, node_keys,
                        {block: (parent, y_keys, {offset: (grandparent, x_keys, {})})},
                    )

    def _window_start(self, keys, key):
        """
        Determine the start index of the width consecutive elements covering a key.

        Parameters
        ----------
        keys : list
            The list of keys.
        key : comparable
            The key to locate.

        Returns
        -------
        int
            The start index of the width consecutive elements covering the key.
        """
        width = self.k - 1
        return min(max(bisect_right(keys, key) - 1, 0), len(keys) - width)

    @classmethod
    def _merged_keys(cls, *chain):
        """
        Determine the merged routing keys for a parent-child chain.

        Parameters
        ----------
        *chain : KaryNode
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
            + cls._merged_keys(*chain[1:])
            + top.routing_keys[slot:]
        )

    @classmethod
    def _merged_children(cls, *chain):
        """
        Determine the merged children for a parent-child chain.

        Parameters
        ----------
        *chain : KaryNode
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
        return top.children[:slot] + cls._merged_children(*chain[1:]) + top.children[slot + 1:]

    def _rebuild(self, old_top, spec, leaves):
        """
        Replace old_top's subtree by the layout in spec.

        Parameters
        ----------
        old_top : KaryNode
            The root of the subtree to be replaced.
        spec : tuple
            The specification for the new subtree layout.
        leaves : iterator
            An iterator over the leaf nodes to be used in the new subtree.
        """
        parent = old_top.parent
        slot = old_top.child_index
        new_top = self._assemble(spec, iter(leaves), parent)
        if parent is None:
            self.root = new_top
        else:
            parent.children[slot] = new_top

    def _assemble(self, spec, leaves, parent):
        """
        Build a subtree according to the specification.

        Parameters
        ----------
        spec : tuple
            A tuple containing the node, its routing keys, and a dictionary mapping child slots to their specifications.
        leaves : iterator
            An iterator over the leaf nodes to be used for unspecified child slots.
        parent : KaryNode
            The parent of the node being assembled.

        Returns
        -------
        KaryNode
            The root of the assembled subtree.
        """
        node, routing_keys, slots = spec
        node.set_routing_keys(routing_keys)
        node.parent = parent
        node.children = [
            self._assemble(slots[slot], leaves, node) if slot in slots else next(leaves)
            for slot in range(self.k)
        ]
        for child in node.children:
            if child is not None:
                child.parent = node
        return node
