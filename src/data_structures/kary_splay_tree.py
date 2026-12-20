"""
Class representing a k-ary splay search tree.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Iterator
from typing import Literal

from ..nodes.kary_node import KAryNode
from .kary_search_tree import KArySearchTree


class KArySplayTree(KArySearchTree):
    """
    Class representing a k-ary splay search tree.

    After initialization, all keys are inserted and the access sequence is
    processed. A search completes before the last visited node is splayed.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        The keys to initialize the tree with.
    access_seq : Iterable[int], default=()
        The sequence of keys to access.
    k : int, default=3
        The maximum number of children per node.
    insertion_strategy : Literal["fixed", "random"], default="random"
        The strategy for inserting keys into the tree.
    seed : int | None, default=None
        The random seed used when insertion_strategy is "random".
    tree_choice : list[list[tuple[int, int, int]]] | None, default=None
        Dynamic-programming choices for fixed construction.
    split_choice : list[list[list[int | None]]] | None, default=None
        Dynamic-programming split choices for fixed construction.

    Attributes
    ----------
    root : KAryNode | None
        The root node of the k-ary splay tree.
    total_search_cost : int
        Cumulative number of nodes visited during searches.
    cumulative_search_costs : list[int]
        Cumulative search costs after each search.
    total_rotations : int
        Total number of local semi-splay and k-splay rebuilds.
    cumulative_rotations : list[int]
        Cumulative rebuild counts after each search.

    Methods
    -------
    _search(key)
        Search for a key, then splay the last visited node.
    _splay(node)
        Splay a node to the root.
    _k_semi_splay(node)
        Rebuild a node with its parent at the root.
    _k_splay(node)
        Rebuild a node, parent, and grandparent.
    """

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        access_seq: Iterable[int] = (),
        k: int = 3,
        insertion_strategy: Literal["fixed", "random"] = "random",
        seed: int | None = None,
        tree_choice: list[list[tuple[int, int, int]]] | None = None,
        split_choice: list[list[list[int | None]]] | None = None,
    ) -> None:
        """
        Initialize a new k-ary splay tree.
        """
        self.total_rotations: int = 0
        self.cumulative_rotations: list[int] = []

        super().__init__(
            node_keys=node_keys,
            access_seq=access_seq,
            k=k, 
            insertion_strategy=insertion_strategy,
            seed=seed, 
            tree_choice=tree_choice, 
            split_choice=split_choice,
        )

    def _search(self, key: int) -> KAryNode:
        """
        Search for a key, then splay the last visited node to the root.

        Parameters
        ----------
        key : int
            The key to search for in the k-ary splay tree.

        Returns
        -------
        KAryNode
            The last node visited. If the key is absent, this node does not
            contain the requested key.
        """
        current_node: KAryNode | None = self.root
        last_accessed: KAryNode | None = None
        cost: int = 0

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

    def _splay(self, node: KAryNode) -> None:
        """
        Splay the given node to the root of the k-ary splay tree.

        Parameters
        ----------
        node : KAryNode
            The non-None node to splay to the root.
        """
        while node.parent is not None:
            if node.parent.parent is None:
                self._k_semi_splay(node)
            else:
                self._k_splay(node)

    def _k_semi_splay(self, node: KAryNode) -> None:
        """
        Rebuild the node and its parent with the node above its parent.

        Parameters
        ----------
        node : KAryNode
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

    def _k_splay(self, node: KAryNode) -> None:
        """
        Rebuild the node, parent and grandparent with the node at the top.

        Parameters
        ----------
        node : KAryNode
            The node to splay; it must have a parent and grandparent.

        The distant case is used when the grandparent and parent can occupy
        separate windows. Otherwise, the close layout is used.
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

    def _distant_spec(
        self,
        node: KAryNode,
        parent: KAryNode,
        grandparent: KAryNode,
        keys: list[int]
    ) -> tuple[KAryNode, list[int], dict[int, tuple]] | None:
        """
        Build the distant k-splay layout when the two windows are disjoint.

        Parameters
        ----------
        node : KAryNode
            The node to splay.
        parent : KAryNode
            The parent of the node.
        grandparent : KAryNode
            The grandparent of the node.
        keys : list[int]
            The merged keys of the three nodes.

        Returns
        -------
        tuple[KAryNode, list[int], dict[int, tuple]] | None
            The distant layout, or None if it does not apply.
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

    def _close_spec(
        self,
        node: KAryNode,
        parent: KAryNode,
        grandparent: KAryNode,
        keys: list[int]
    ) -> tuple[KAryNode, list[int], dict[int, tuple]] | None:
        """
        Build the close k-splay layout when nodes share overlapping windows.

        Parameters
        ----------
        node : KAryNode
            The node to splay.
        parent : KAryNode
            The parent of the node.
        grandparent : KAryNode
            The grandparent of the node.
        keys : list[int]
            The merged keys of the three nodes.

        Returns
        -------
        tuple[KAryNode, list[int], dict[int, tuple]] | None
            The close layout, or None if it cannot be found.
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

    def _window_start(self, keys: list[int], key: int) -> int:
        """
        Return the start index of the window covering a key.

        Parameters
        ----------
        keys : list[int]
            The merged keys.
        key : int
            The key to locate.

        Returns
        -------
        int
            The start index of the covering window.
        """
        width = self.k - 1
        return min(max(bisect_right(keys, key) - 1, 0), len(keys) - width)

    @classmethod
    def _merged_keys(cls, *chain: KAryNode) -> list[int]:
        """
        Merge routing keys along a parent-child chain.

        Parameters
        ----------
        *chain : KAryNode
            The nodes forming the parent-child chain, starting from the top.

        Returns
        -------
        list[int]
            The merged routing keys.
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
    def _merged_children(cls, *chain: KAryNode) -> list[KAryNode | None]:
        """
        Merge child slots along a parent-child chain.

        Parameters
        ----------
        *chain : KAryNode
            The nodes forming the parent-child chain, starting from the top.

        Returns
        -------
        list[KAryNode]
            The merged children of the chain.
        """
        top = chain[0]
        if len(chain) == 1:
            return list(top.children)
        slot = chain[1].child_index
        return top.children[:slot] + cls._merged_children(*chain[1:]) + top.children[slot + 1:]

    def _rebuild(
        self,
        old_top: KAryNode,
        spec: tuple[KAryNode, list[int], dict[int, tuple]],
        leaves: Iterator[KAryNode | None],
    ) -> None:
        """
        Replace a subtree with the layout described by spec.

        Parameters
        ----------
        old_top : KAryNode
            The root of the subtree to be replaced.
        spec : tuple[KAryNode, list[int], dict[int, tuple]]
            The specification for the new subtree layout.
        leaves : Iterator[KAryNode | None]
            An iterator over the leaf nodes to be used in the new subtree.
        """
        parent = old_top.parent
        slot = old_top.child_index
        new_top = self._assemble(spec, iter(leaves), parent)
        if parent is None:
            self.root = new_top
        else:
            parent.set_child(slot, new_top)

    def _assemble(
        self,
        spec: tuple[KAryNode, list[int], dict[int, tuple]],
        leaves: Iterator[KAryNode | None],
        parent: KAryNode | None,
    ) -> KAryNode:
        """
        Build a subtree from a layout specification.

        Parameters
        ----------
        spec : tuple[KAryNode, list[int], dict[int, tuple]]
            The node, routing keys, and nested child layouts.
        leaves : Iterator[KAryNode | None]
            An iterator over the leaf nodes to be used for unspecified child slots.
        parent : KAryNode | None
            The parent of the node being assembled.

        Returns
        -------
        KAryNode
            The root of the assembled subtree.
        """
        node, routing_keys, slots = spec
        node.set_routing_keys(routing_keys)
        node.parent = parent
        node.children = [None] * self.k
        for slot in range(self.k):
            child = (
                self._assemble(slots[slot], leaves, node)
                if slot in slots
                else next(leaves)
            )
            node.set_child(slot, child)
        return node
