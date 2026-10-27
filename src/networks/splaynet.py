from src.nodes.node import Node


class SplayNetwork:
    """
    A class representing a splay tree network based on Sleator and Tarjan's
    splay tree and Chen Avin and Stefan Schmid's SplayNet.

    This network dynamically adjusts its structure based on communication
    patterns to reduce communication costs. Before each communication
    request is executed, splay operations rearrange the tree so that the
    communicating nodes become neighbors.

    Since communication takes place after the splaying operations, each
    request incurs a communication cost of one. Therefore, the cumulative
    communication cost equals the total number of requests processed.

    Attributes
    ----------
    root : Node
        The root node of the splay tree.

    communication_cost : int
        The cumulative communication cost, equal to the number of
        communication requests processed.

    rotations : int
        The cumulative number of rotations performed during splay operations.
    """
    def __init__(self):
        self.root = None
        self.communication_cost = 0
        self.rotations = 0

    def insert(self, key):
        """
        Inserts a key into the splay network and returns the inserted node.

        In contrast to the work of Sleator and Tarjan, this implementation 
        does not perform a splay operation after insertion.

        Args
        ----
            key : int
                The value to be inserted into the splay network.

        Returns
        -------
            node : Node
                The node that was inserted into the splay network.
        """
        if not self.root:
            self.root = Node(key)
            node = self.root
        else:
            node = self._insert(self.root, key)
        return node

    def _insert(self, current_node, key):
        """
        Helper method to insert a key into the splay network starting from the given node.

        Args
        ----
            current_node : Node
                The node from which to start the insertion.

            key : int
                The value to be inserted into the splay network.

        Returns
        -------
            node : Node
                The node that was inserted into the splay network.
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
        Searches for a node with the given key in the splay network.

        Args
        ----
            key : int
                The value to search for in the splay network.

        Returns
        -------
            current_node : Node
                The found node (or None if not found).
        """
        current_node = self.root

        while current_node and current_node.key != key:
            if key < current_node.key:
                current_node = current_node.left
            else:
                current_node = current_node.right

        return current_node

    def request(self, sender_key, receiver_key):
        """
        Handles a request from a sender node to a receiver node in the splay network.

        The sender replaces the LCA within its subtree, and the receiver is
        then splayed until it is a direct child of the sender. Consequently,
        successful requests make the communicating nodes adjacent.

        Args
        ----
            sender_key : int
                The key of the sender node.

            receiver_key : int
                The key of the receiver node.

        Returns
        -------
            path_length : int
                The path length between the sender and receiver nodes, or None if any of the nodes are not found.
        """
        if sender_key == receiver_key:
            return None

        lca_node = self._lca(sender_key, receiver_key)
        sender_node = self.search(sender_key)
        receiver_node = self.search(receiver_key)

        if not lca_node or not sender_node or not receiver_node:
            return None

        # Replace the LCA in its current subtree. Saving its parent before
        # rotating is important because the LCA may move during the splay.
        lca_parent = lca_node.parent
        self._splay_from_to(sender_node, lca_parent)

        # The receiver is now in the sender's subtree, so make it adjacent.
        self._splay_from_to(receiver_node, sender_node)

        self.communication_cost += 1
        return 1

    def _lca(self, key1, key2):
        """
        Finds the lowest common ancestor (LCA) of two nodes with the given keys in the splay network.

        Args
        ----
            key1 : int
                The key of the first node.

            key2 : int
                The key of the second node.

        Returns
        -------
            lca_node : Node
                The lowest common ancestor node of the two given keys.
        """
        current_node = self.root
        while current_node:
            if key1 < current_node.key and key2 < current_node.key:
                current_node = current_node.left
            elif key1 > current_node.key and key2 > current_node.key:
                current_node = current_node.right
            else:
                return current_node
        return None

    def _splay_from_to(self, node, target):
        """
        Splays the given node towards the target node in the splay network.

        Args
        ----
            node : Node
                The node to be splayed.

            target : Node
                The target node to splay towards.
        """
        while node != target and node.parent != target:
            if node.parent == None:
                break
            if target is not None and node.parent.parent == target:
                # Do not rotate past the requested subtree boundary.
                if node.is_left_child:
                    self._rotate_right(node.parent)
                else:
                    self._rotate_left(node.parent)
            elif node.parent.parent == None:
                if node.is_left_child:
                    self._rotate_right(node.parent)
                else: # node.is_right_child
                    self._rotate_left(node.parent)
            elif node.is_left_child and node.parent.is_left_child:
                self._rotate_right(node.parent.parent)
                self._rotate_right(node.parent)
            elif node.is_right_child and node.parent.is_right_child:
                self._rotate_left(node.parent.parent)
                self._rotate_left(node.parent)
            elif node.is_right_child and node.parent.is_left_child:
                self._rotate_left(node.parent)
                self._rotate_right(node.parent)
            else:
                self._rotate_right(node.parent)
                self._rotate_left(node.parent)
 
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
