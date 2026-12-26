"""Class representing a k-ary splay search tree."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Iterator
from typing import Literal

from ..nodes.kary_node import KAryNode
from .kary_search_tree import KArySearchTree


class KArySplayTree(KArySearchTree):
    """
    Move each successfully accessed node to the root of a k-ary search tree.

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
    tree_choice : list[list[tuple[int, int, int]]] | None, default=None
        Root indices and child counts for fixed construction.
    split_choice : list[list[list[int | None]]] | None, default=None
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
    total_rotations : int
        Total rotation units. A semi-splay costs one unit and a full splay
        costs two.
    cumulative_rotations : list of int
        Running total of rotation units after each access, including
        accesses to the root.

    Methods
    -------
    _search(key)
        Record the search cost, splay the matching node and record the
        rotation count.
    _splay(node)
        Promote a node to the root using full splays and a final semi-splay
        if needed.
    _k_semi_splay(node)
        Promote a child above its parent and add one rotation unit.
    _k_splay(node)
        Promote a node above its grandparent and add two rotation units.
    _distant_spec(node, parent, grandparent, keys)
        Choose disjoint separator blocks for the parent and grandparent.
    _close_spec(node, parent, grandparent, keys)
        Nest the grandparent's block inside the parent's interval.
    _window_start(keys, key)
        Choose a block of k - 1 separators covering the given identifier.
    _merged_keys(*chain)
        Replace each path child position by its routing array in search
        order.
    _merged_children(*chain)
        Collect all child positions outside the restructuring path.
    _rebuild(old_top, spec, leaves)
        Apply the new layout and reconnect it at the former subtree
        position.
    _assemble(spec, leaves, parent)
        Assign separators and consume one subtree root per external child
        position.

    Notes
    -----
    Search cost is recorded before restructuring. For m successful accesses,
    total_search_cost equals total_rotations + m. This identity counts a
    double promotion as two rotation units.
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
        Initialize the KArySplayTree instance.
        """
        super().__init__(
            node_keys=node_keys,
            access_seq=access_seq,
            k=k,
            insertion_strategy=insertion_strategy,
            seed=seed,
            tree_choice=tree_choice,
            split_choice=split_choice,
        )

    @property
    def total_rotations(self) -> int:
        """Backward-compatible alias for total restructuring cost."""
        return self.total_restructuring_cost

    @total_rotations.setter
    def total_rotations(self, value: int) -> None:
        self.total_restructuring_cost = value

    @property
    def cumulative_rotations(self) -> list[int]:
        """Backward-compatible alias for cumulative restructuring costs."""
        return self.cumulative_restructuring_costs

    @cumulative_rotations.setter
    def cumulative_rotations(self, value: list[int]) -> None:
        self.cumulative_restructuring_costs = value

    def _search(self, key: int) -> KAryNode | None:
        """
        Record the search cost, splay the matching node and record the rotation
        count.

        Parameters
        ----------
        key : int
            Identifier to locate.

        Returns
        -------
        KAryNode | None
            The matching node, or None if the search reaches an empty position.
        """
        node = super()._search(key)
        if node is not None:
            self._splay(node)
        self.cumulative_restructuring_costs[-1] = self.total_restructuring_cost
        return node

    def _splay(self, node: KAryNode) -> None:
        """
        Promote a node to the root using full splays and a final semi-splay if
        needed.

        Parameters
        ----------
        node : KAryNode
            Node to promote.
        """
        while node.parent is not None:
            if node.parent.parent is None:
                self._k_semi_splay(node)
            else:
                self._k_splay(node)

    def _k_semi_splay(self, node: KAryNode) -> None:
        """
        Promote a child above its parent and add one rotation unit.

        Parameters
        ----------
        node : KAryNode
            Node to promote.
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
        self.total_restructuring_cost += 1

    def _k_splay(self, node: KAryNode) -> None:
        """
        Promote a node above its grandparent and add two rotation units.

        Parameters
        ----------
        node : KAryNode
            Node to promote.
        """
        parent = node.parent
        grandparent = parent.parent
        keys = self._merged_keys(grandparent, parent, node)
        leaves = self._merged_children(grandparent, parent, node)

        spec = self._distant_spec(node, parent, grandparent, keys)
        if spec is None:
            spec = self._close_spec(node, parent, grandparent, keys)

        self._rebuild(grandparent, spec, leaves)
        self.total_restructuring_cost += 2

    def _distant_spec(
        self,
        node: KAryNode,
        parent: KAryNode,
        grandparent: KAryNode,
        keys: list[float]
    ) -> tuple[KAryNode, list[float], dict[int, tuple]] | None:
        """
        Choose disjoint separator blocks for the parent and grandparent.

        Parameters
        ----------
        node : KAryNode
            Node to promote.
        parent : KAryNode
            Parent of the node, or None for a root.
        grandparent : KAryNode
            Grandparent of the node before promotion.
        keys : list[float]
            Merged routing elements in interval order.

        Returns
        -------
        tuple[KAryNode, list[float], dict[int, tuple]] | None
            A layout with both nodes as children of the promoted node, or None
            when at most k - 1 separators lie between them.
        """
        width = self.k - 1
        # Each block of width w covers w + 1 consecutive child positions.
        first, second = sorted(
            (grandparent, parent), key=lambda x: x.key
        )
        p = bisect_right(keys, first.key)
        q = bisect_right(keys, second.key)
        if q - p <= width:
            return None

        # Leave at least one separator between the two blocks.
        a = max(0, p - width)
        b = min(q, 2 * width)
        remaining = keys[:a] + keys[a + width:b] + keys[b + width:]
        return (
            node, remaining,
            {
                a: (first, keys[a:a + width], {}),
                b - width: (second, keys[b:b + width], {}),
            },
        )

    def _close_spec(
        self, node: KAryNode, parent: KAryNode, grandparent: KAryNode,
        keys: list[float],
    ) -> tuple[KAryNode, list[float], dict[int, tuple]]:
        """
        Nest the grandparent's block inside the parent's interval.

        Parameters
        ----------
        node : KAryNode
            Node to promote.
        parent : KAryNode
            Parent of the node, or None for a root.
        grandparent : KAryNode
            Grandparent of the node before promotion.
        keys : list[float]
            Merged routing elements in interval order.

        Returns
        -------
        tuple[KAryNode, list[float], dict[int, tuple]]
            A layout in which the promoted node becomes the parent of its former
            parent, with the grandparent one level below.
        """
        width = self.k - 1
        p = bisect_right(keys, grandparent.key)
        q = bisect_right(keys, parent.key)
        # Outer block covers both positions, inner block covers p.
        outer = max(0, max(p, q) - 2 * width)
        inner = max(outer, p - width)
        x_keys = keys[inner:inner + width]
        rest = keys[:inner] + keys[inner + width:]
        y_keys = rest[outer:outer + width]
        remaining = rest[:outer] + rest[outer + width:]
        nested = {inner - outer: (grandparent, x_keys, {})}
        return node, remaining, {outer: (parent, y_keys, nested)}

    def _window_start(self, keys: list[float], key: int) -> int:
        """
        Choose a block of k - 1 separators covering the given identifier.

        Parameters
        ----------
        keys : list[float]
            Merged routing elements in interval order.
        key : int
            Identifier to locate.

        Returns
        -------
        int
            First index of the block in the merged array.
        """
        width = self.k - 1
        return min(max(bisect_right(keys, key) - 1, 0), len(keys) - width)

    @classmethod
    def _merged_keys(cls, *chain: KAryNode) -> list[float]:
        """
        Replace each path child position by its routing array in search order.

        Parameters
        ----------
        *chain : KAryNode
            Consecutive nodes on a path, starting at the highest node.

        Returns
        -------
        list[float]
            Merged separators for the local rebuild.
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
        Collect all child positions outside the restructuring path.

        Parameters
        ----------
        *chain : KAryNode
            Consecutive nodes on a path, starting at the highest node.

        Returns
        -------
        list[KAryNode | None]
            Subtree roots and empty positions in routing order.
        """
        top = chain[0]
        if len(chain) == 1:
            return list(top.children)
        slot = chain[1].child_index
        return top.children[:slot] + cls._merged_children(*chain[1:]) + top.children[slot + 1:]

    def _rebuild(
        self,
        old_top: KAryNode,
        spec: tuple[KAryNode, list[float], dict[int, tuple]],
        leaves: Iterable[KAryNode | None],
    ) -> None:
        """
        Apply the new layout and reconnect it at the former subtree position.

        Parameters
        ----------
        old_top : KAryNode
            Root of the subtree before restructuring.
        spec : tuple[KAryNode, list[float], dict[int, tuple]]
            Tuple containing a node, its new separators and a mapping from child
            positions to nested tuples.
        leaves : Iterable[KAryNode | None]
            Unchanged subtree roots in interval order, including None for empty
            positions.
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
        spec: tuple[KAryNode, list[float], dict[int, tuple]],
        leaves: Iterator[KAryNode | None],
        parent: KAryNode | None,
    ) -> KAryNode:
        """
        Assign separators and consume one subtree root per external child
        position.

        Parameters
        ----------
        spec : tuple[KAryNode, list[float], dict[int, tuple]]
            Tuple containing a node, its new separators and a mapping from child
            positions to nested tuples.
        leaves : Iterator[KAryNode | None]
            Unchanged subtree roots in interval order, including None for empty
            positions.
        parent : KAryNode | None
            Parent of the node, or None for a root.

        Returns
        -------
        KAryNode
            Root of the assembled subtree.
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
