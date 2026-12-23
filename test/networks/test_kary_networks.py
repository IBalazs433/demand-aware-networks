from itertools import accumulate

import pytest

from src.data_structures import KArySplayTree
from src.data_structures import KArySearchTree
from src.networks import KAryTreeNetwork
from src.networks import KArySplayTreeNetwork
from test.helpers import assert_splay_network_counters


def node_by_key(tree, key):
    node = tree.root
    while node is not None and node.key != key:
        node = node.children[node.child_index_for(key)]
    return node


def assert_kary_invariants(tree, keys):
    seen = set()

    def visit(node, parent, lower, upper):
        if node is None:
            return
        assert node not in seen
        seen.add(node)
        assert node.parent is parent
        assert len(node.children) == tree.k
        assert len(node.routing_keys) == tree.k - 1
        assert node.routing_keys == sorted(node.routing_keys)
        assert lower <= node.key < upper
        bounds = [lower, *node.routing_keys, upper]
        for index, child in enumerate(node.children):
            visit(child, node, bounds[index], bounds[index + 1])

    visit(tree.root, None, float("-inf"), float("inf"))
    assert {node.key for node in seen} == set(keys)


@pytest.mark.parametrize("k", [2, 3, 5])
def test_static_tree_searches_existing_keys(k):
    tree = KArySearchTree(range(1, 11), k=k, seed=4)
    before = tree.total_search_cost

    assert tree._search(7).key == 7
    assert tree.total_search_cost > before
    assert len(tree.cumulative_search_costs) == 1
    assert_kary_invariants(tree, range(1, 11))


def test_static_network_counts_path_distance():
    network = KAryTreeNetwork(
        range(7),
        [(0, 6), (2, 3), (1, 5)],
        seed=2,
    )

    assert network.cumulative_communication_costs[-1] == network.total_communication_cost
    assert len(network.cumulative_communication_costs) == 3
    assert_kary_invariants(network, range(7))


@pytest.mark.parametrize("k", [2, 3, 4])
def test_splay_tree_accesses_splay_found_node(k):
    tree = KArySplayTree(range(1, 12), k=k, seed=1)

    assert tree._search(8).key == 8
    assert tree.root.key == 8
    assert_kary_invariants(tree, range(1, 12))


@pytest.mark.parametrize("k", [0, 1])
def test_kary_network_validates_arity(k):
    with pytest.raises(ValueError, match="k must be at least 2"):
        KAryTreeNetwork(range(3), k=k)


@pytest.mark.parametrize("k", [0, 1])
def test_kary_splay_network_validates_arity(k):
    with pytest.raises(ValueError, match="k must be at least 2"):
        KArySplayTreeNetwork(range(3), k=k)


def test_kary_network_boundary_request_is_processed():
    network = KAryTreeNetwork(range(3), [(0, 2)], k=3)

    assert len(network.cumulative_communication_costs) == 1
    assert network.cumulative_communication_costs[-1] == network.total_communication_cost


def test_splay_network_makes_distinct_request_endpoints_adjacent():
    network = KArySplayTreeNetwork(range(15), [(1, 13)], seed=3)

    sender = node_by_key(network, 1)
    receiver = node_by_key(network, 13)
    assert sender.parent is receiver or receiver.parent is sender
    assert network.total_rotations == 4
    assert_splay_network_counters(network, 1)
    assert_kary_invariants(network, range(15))


def test_splay_network_lca_does_not_restructure():
    network = KArySplayTreeNetwork(range(10), seed=3)
    root = network.root

    for u in range(10):
        for v in range(10):
            ancestor = network._lca(u, v)
            for key in (u, v):
                node = network._search(key)
                while node is not ancestor:
                    node = node.parent
                    assert node is not None
            assert (ancestor.parent is None) == (ancestor is root)

    assert network.root is root
