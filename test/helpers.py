"""Shared invariant checks and brute-force oracles for the tree tests."""

from functools import lru_cache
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


