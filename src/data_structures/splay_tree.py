from src.nodes.node import Node


class SplayTree:
    """ 
    A class representing a bottom-up splay tree based on Sleator and Tarjan's work.

    A bottom-up splay tree is a self-adjusting binary search tree
    that performs splay operations to move accessed elements to the root, 
    improving access times for frequently accessed elements.

    Attributes
    ----------
    root : Node
        The root node of the splay tree.

    search_cost : int
        The cumulative cost of search operations, i.e., 
        the total number of nodes visited during all search operations.
    
    rotations : int
        The cumulative number of rotations performed during splay operations.
    """
    def __init__(self):
        self.root = None
        self.search_cost = 0
        self.rotations = 0

    def insert(self, key):
        """
        Inserts a key into the splay tree and returns the inserted node.

        In contrast to the work of Sleator and Tarjan, this implementation 
        does not perform a splay operation after insertion.

        Args
        ----
            key : int
                The value to be inserted into the splay tree.

        Returns
        -------
            node : Node
                The node that was inserted into the splay tree.
        """
        if not self.root:
            self.root = Node(key)
            node = self.root
        else:
            node = self._insert(self.root, key)
        return node

    def _insert(self, current_node, key):
        """
        Helper method to insert a key into the splay tree starting from the given node.

        Args
        ----
            current_node : Node
                The node from which to start the insertion.

            key : int
                The value to be inserted into the splay tree.

        Returns
        -------
            node : Node
                The node that was inserted into the splay tree.
        """

        if key < current_node.key:
            if current_node.left:
                return self._insert(current_node.left, key)
            else:
                current_node.left = Node(key, parent=current_node)
                return current_node.left
        else:
            if current_node.right:
                return self._insert(current_node.right, key)
            else:
                current_node.right = Node(key, parent=current_node)
                return current_node.right

    def search(self, key):
        """
        Searches for a key in the splay tree and returns the corresponding node if found.

        Args
        ----
            key : int
                The value to search for in the splay tree.

        Returns
        -------
            node : Node or None
                The node containing the key if found, otherwise None.
        
        Effects
        -------
            Updates the search_cost attribute with the number of nodes visited during the search.
            Updates the structure of the splay tree by performing rotations to move 
            the node if found or the last accessed node if not found to the root.

        """
        current_node = self.root

        while current_node:
            self.search_cost += 1
            if key == current_node.key:
                self._splay(current_node)
                return current_node
            elif key < current_node.key:
                if current_node.left:
                    current_node = current_node.left
                else:
                    self._splay(current_node)
                    return None
            else:
                if current_node.right:
                    current_node = current_node.right
                else:
                    self._splay(current_node)
                    return None
        return None

    def _splay(self, node):
        """
        Splays the given node to the root of the splay tree using rotations.

        Args
        ----
            node : Node
                The node to be splayed to the root.

        Returns
        -------
            node : Node
                The node that was splayed to the root.

        Effects
        -------
            Updates the structure of the splay tree by performing rotations to move the node to the root.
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
        Performs a left rotation on the given node.

        Args
        ----
            node : Node
                The node on which to perform the left rotation.

        Effects
        -------
            Updates the structure of the splay tree by rotating the node to the left.
        """
        self.rotations += 1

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
        Performs a right rotation on the given node.

        Args
        ----
            node : Node
                The node on which to perform the right rotation.

        Effects
        -------
            Updates the structure of the splay tree by rotating the node to the right.
        """
        self.rotations += 1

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