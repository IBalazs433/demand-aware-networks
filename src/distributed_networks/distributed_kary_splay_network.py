"""Distributed concurrent k-ary self-adjusting networks."""

from src.data_structures.kary_splay_tree import KarySplayTree
from src.distributed_networks.distributed_network import DistributedNetworkMixin
from src.nodes.distributed_kary_node import DistributedKaryNode


class DistributedKarySplayNetwork(DistributedNetworkMixin, KarySplayTree):
    """
    Process concurrent requests in rounds using the shared DiSplayNet scheduler.

    One request arrives per round in sequence order. Request work is one
    communication plus one rotation unit per semi-splay or two per full
    splay. The ``rounds`` attribute is the makespan.

    Attributes
    ----------
    request_seq : list
        The sequence of requests to be processed.
    rounds : int
        The makespan of the request processing.
    node_class : type
        The class used for the nodes in the network.
    """

    node_class = DistributedKaryNode

    def __init__(
        self, node_keys=(), request_seq=(), k=3,
        insertion_strategy="random", seed=None, tree_choice=None, split_choice=None,
    ):
        """
        Initialize the distributed k-ary splay network with the given parameters.
        """
        self.request_seq = list(request_seq)
        super().__init__(
            node_keys, k=k, insertion_strategy=insertion_strategy, seed=seed,
            tree_choice=tree_choice, split_choice=split_choice,
        )
        self._run_requests()

    @staticmethod
    def _search_child(node, key):
        """
        Return the child of the given node that should be followed to reach the specified key.

        Parameters
        ----------
        node : DistributedKaryNode
            The node whose child is to be determined.
        key : hashable
            The key to be located in the subtree.
        Returns
        -------
        DistributedKaryNode
            The child node that should be followed to reach the specified key.
        """
        return node.children[node.child_index_for(key)]

    @staticmethod
    def _subtree_contains(node, key):
        """
        Check if the subtree rooted at the given node contains the specified key.

        Parameters
        ----------
        node : DistributedKaryNode
            The root of the subtree to be checked.
        key : hashable
            The key to be located in the subtree.

        Returns
        -------
        bool
            True if the subtree contains the key, False otherwise.
        """
        return node.routes_to(key)

    def _step(self, node, other, lca):
        """
        Perform a single step of the distributed k-ary splay operation for the given node.

        Parameters
        ----------
        node : DistributedKaryNode
            The node to be adjusted.
        other : DistributedKaryNode
            The other node involved in the operation.
        lca : DistributedKaryNode
            The lowest common ancestor of the node and the other node.

        Returns
        -------
        None
        """
        if self._is_zig(node, other, lca):
            self._k_semi_splay(node)
        else:
            self._k_splay(node)
