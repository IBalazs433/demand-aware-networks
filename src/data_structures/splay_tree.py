"""
Class representing a Splay Tree, a self-adjusting Binary Search Tree (BST), 
that splays the last accessed node to the root.
"""

from .bst import BinarySearchTree


class SplayTree(BinarySearchTree):
    """
    A class representing a Splay Tree, a self-adjusting Binary Search Tree (BST),
    that splays the last accessed node to the root.

    After initialization, the Splay Tree will have all the keys inserted and 
    the access sequence processed.

    Parameters
    ----------
    node_keys : iterable of int
        The keys to be inserted into the Splay Tree.
    access_seq : iterable of int or None, optional
        The sequence of keys to access after insertion.
    insertion_strategy : {"fixed", "random"}, default="random"
        The strategy for inserting keys into the Splay Tree.
    seed : int or None, optional
        The random seed used when insertion_strategy is "random".

    Attributes
    ----------
    root : Node or None
        The root node of the Splay Tree.
    total_search_cost : int
        Cumulative number of nodes visited during all searches.
    cumulative_search_costs : list of int
        Cumulative search costs after each search.
    total_rotations : int
        Total number of rotations performed during splay operations.
    cumulative_rotations : list of int
        Cumulative number of rotations after each splay operation.

    Notes
    -----
    The Splay Tree performs rotations to move the last accessed node to the root, 
    which helps to keep frequently accessed nodes near the top of the tree.
    """

    def __init__(
        self, 
        node_keys=(),
        access_seq=(),
        insertion_strategy="random", 
        seed=None
    ):
        """
        Initialize the Splay Tree with the given keys and access sequence.

        Parameters
        ----------
        node_keys : iterable of int
            The keys to be inserted into the Splay Tree.
        access_seq : iterable of int or None, optional
            The sequence of keys to access after insertion.
        insertion_strategy : {"fixed", "random"}, default="random"
            The strategy for inserting keys into the Splay Tree.
        seed : int or None, optional
            The random seed used when insertion_strategy is "random".
        """
        self.total_rotations = 0
        self.cumulative_rotations = []
        
        super().__init__(
            node_keys=node_keys,
            access_seq=access_seq,
            insertion_strategy=insertion_strategy,
            seed=seed,
        )

    def _search(self, key):
        """
        Search for a key in the Splay Tree and splay the accessed node to the root.

        Parameters
        ----------
        key : int
            The key to search for in the Splay Tree.

        Returns
        -------
        Node or None
            The node containing the key if found, otherwise None.
        """
        current_node = self.root
        last_accessed = None
        cost = 0

        while current_node:
            cost += 1
            if key == current_node.key:
                last_accessed = current_node
                self._splay(current_node)
                break
            elif key < current_node.key:
                if current_node.left:
                    last_accessed = current_node
                    current_node = current_node.left
                else:
                    self._splay(current_node)
                    current_node = None
            else: # key > current_node.key
                if current_node.right:
                    last_accessed = current_node
                    current_node = current_node.right
                else:
                    self._splay(current_node)
                    current_node = None

        self.total_search_cost += cost
        self.cumulative_search_costs.append(self.total_search_cost)
        self.cumulative_rotations.append(self.total_rotations)
        return last_accessed

    def _splay(self, node):
        """
        Splay the given node to the root of the Splay Tree using rotations.

        Parameters
        ----------
        node : Node
            The node to splay to the root.

        Returns
        -------
        Node
            The node after being splayed to the root.
        """
        while node.parent:
            if not node.parent.parent:
                if node.is_left_child:
                    self._rotate_right(node.parent)
                else:
                    self._rotate_left(node.parent)
            elif node.is_left_child and node.parent.is_left_child:
                self._rotate_right(node.parent.parent)
                self._rotate_right(node.parent)
            elif node.is_right_child and node.parent.is_right_child:
                self._rotate_left(node.parent.parent)
                self._rotate_left(node.parent)
            elif node.is_left_child and node.parent.is_right_child:
                self._rotate_right(node.parent)
                self._rotate_left(node.parent)
            else:  # node.is_right_child and node.parent.is_left_child
                self._rotate_left(node.parent)
                self._rotate_right(node.parent)
        return node

    def _rotate_left(self, node):
        """
        Perform a left rotation on the given node and update the parent and child pointers accordingly.

        Parameters
        ----------
        node : Node
            The node to rotate left.
        """
        self.total_rotations += 1

        right_child = node.right
        node.right = right_child.left
        if right_child.left:
            right_child.left.parent = node
        right_child.parent = node.parent
        if not node.parent:
            self.root = right_child
        elif node == node.parent.left:
            node.parent.left = right_child
        else:
            node.parent.right = right_child
        right_child.left = node
        node.parent = right_child

    def _rotate_right(self, node):
        """
        Perform a right rotation on the given node and update the parent and child pointers accordingly.

        Parameters
        ----------
        node : Node
            The node to rotate right.
        """
        self.total_rotations += 1

        left_child = node.left
        node.left = left_child.right
        if left_child.right:
            left_child.right.parent = node
        left_child.parent = node.parent
        if not node.parent:
            self.root = left_child
        elif node == node.parent.left:
            node.parent.left = left_child
        else:
            node.parent.right = left_child
        left_child.right = node
        node.parent = left_child
