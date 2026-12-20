"""Shared invariant checks and brute-force oracles for the tree tests."""

from functools import lru_cache
from itertools import combinations
def bst_nodes(root):
    if root is None:
        return []
    return bst_nodes(root.left) + [root] + bst_nodes(root.right)


def bst_depths(root):
    """Map key -> number of nodes on the path from the root (keys unique)."""
    depths = {}
    stack = [(root, 1)]
    while stack:
        node, depth = stack.pop()
        if node is not None:
            depths[node.key] = depth
            stack += [(node.left, depth + 1), (node.right, depth + 1)]
    return depths


def assert_bst_invariants(tree, expected_keys=None):
    """Ordering, parent links and (optionally) the exact multiset of keys."""
    seen = set()

    def visit(node, parent, lower, upper):
        if node is None:
            return
        assert id(node) not in seen
        seen.add(id(node))
        assert node.parent is parent
        assert lower is None or node.key >= lower
        assert upper is None or node.key < upper
        visit(node.left, node, lower, node.key)
        visit(node.right, node, node.key, upper)

    visit(tree.root, None, None, None)
    if expected_keys is not None:
        assert sorted(node.key for node in bst_nodes(tree.root)) == sorted(
            expected_keys
        )


def ternary_nodes(root):
    if root is None:
        return []
    nodes = [root]
    for child in root.children:
        nodes += ternary_nodes(child)
    return nodes


def ternary_depths(root):
    depths = {}
    stack = [(root, 1)]
    while stack:
        node, depth = stack.pop()
        if node is not None:
            depths[node.key] = depth
            stack += [(child, depth + 1) for child in node.children]
    return depths


def assert_ternary_invariants(tree, expected_keys=None):
    """Parent links, child ranges defined by routing keys, and key set."""
    seen = set()

    def visit(node, parent, lower, upper):
        if node is None:
            return
        assert id(node) not in seen
        seen.add(id(node))
        assert node.parent is parent
        assert len(node.children) == 3
        assert len(node.routing_keys) == 2
        assert node.routing_keys == sorted(node.routing_keys)
        assert lower <= node.key < upper
        bounds = [lower, *node.routing_keys, upper]
        for index, child in enumerate(node.children):
            visit(child, node, bounds[index], bounds[index + 1])

    visit(tree.root, None, float("-inf"), float("inf"))
    if expected_keys is not None:
        assert sorted(node.key for node in ternary_nodes(tree.root)) == sorted(
            expected_keys
        )


def assert_costs_consistent(tree, access_seq):
    assert len(tree.cumulative_search_costs) == len(access_seq)
    assert tree.cumulative_search_costs == sorted(tree.cumulative_search_costs)
    if access_seq:
        assert tree.cumulative_search_costs[-1] == tree.total_search_cost
    else:
        assert tree.total_search_cost == 0


def assert_splay_network_counters(network, request_count):
    """Check rotation cost separately from successful communication counts."""
    assert network.total_communication_cost == request_count
    assert network.cumulative_communication_costs == list(range(1, request_count + 1))
    rotations = network.cumulative_rotations
    assert len(rotations) == request_count
    assert rotations == sorted(rotations)
    assert network.total_rotations == (rotations[-1] if rotations else 0)


def static_cost(depths, access_seq):
    return sum(depths[key] for key in access_seq)


def brute_force_bst_cost(weights):
    """Minimum weighted cost of any BST over keys with the given weights."""

    @lru_cache(None)
    def best(start, end):
        if start > end:
            return 0
        total = sum(weights[start:end + 1])
        return total + min(
            best(start, root - 1) + best(root + 1, end)
            for root in range(start, end + 1)
        )

    return best(0, len(weights) - 1)


def brute_force_ternary_cost(weights, arity=3):
    """Minimum weighted cost of any ternary tree, by exhaustive search."""

    def partitions(start, end, count):
        """All ways to cut [start, end] into count consecutive groups."""
        if count == 0:
            yield () if start > end else None
            return
        for cuts in combinations(range(start + 1, end + 1), count - 1):
            bounds = (start, *cuts, end + 1)
            yield tuple(zip(bounds, (b - 1 for b in bounds[1:])))

    @lru_cache(None)
    def tree(start, end):
        total = sum(weights[start:end + 1])
        best = float("inf")
        for root in range(start, end + 1):
            for left in range(arity + 1):
                for right in range(arity + 1 - left):
                    best = min(
                        best,
                        forest(start, root - 1, left)
                        + forest(root + 1, end, right),
                    )
        return total + best

    @lru_cache(None)
    def forest(start, end, count):
        if start > end:
            return 0 if count == 0 else float("inf")
        if count == 0 or count > end - start + 1:
            return float("inf")
        best = float("inf")
        for groups in partitions(start, end, count):
            best = min(best, sum(tree(a, b) for a, b in groups))
        return best

    return tree(0, len(weights) - 1)
