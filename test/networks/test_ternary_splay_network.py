import random

import pytest

from src.data_structures.ternary_splay_tree import TernarySplayTree
from src.networks.ternary_splay_network import TernarySplayNetwork
from test.helpers import assert_splay_network_counters


def assert_valid(network, keys):
    seen = []

    def visit(node, parent):
        assert node.parent is parent
        seen.append(node.key)
        for child in node.children:
            if child is not None:
                visit(child, node)

    visit(network.root, None)
    assert sorted(seen) == sorted(keys)
    for key in keys:
        assert network._search(key) is not None


def test_is_a_ternary_splay_tree_with_all_keys():
    keys = list(range(15))
    network = TernarySplayNetwork(keys, seed=1)

    assert isinstance(network, TernarySplayTree)
    assert_valid(network, keys)
    assert network.total_communication_cost == 0
    assert network.total_rotations == 0


@pytest.mark.parametrize("seed", range(6))
def test_requests_make_endpoints_adjacent_and_keep_all_keys(seed):
    rng = random.Random(seed)
    keys = list(range(20))
    requests = [tuple(rng.sample(keys, 2)) for _ in range(40)]
    network = TernarySplayNetwork(keys, requests, seed=seed)

    assert_valid(network, keys)
    assert_splay_network_counters(network, len(requests))


@pytest.mark.parametrize("seed", range(4))
def test_each_request_leaves_receiver_under_sender(seed):
    rng = random.Random(seed)
    keys = list(range(12))
    requests = []
    for _ in range(15):
        requests.append(tuple(rng.sample(keys, 2)))
        network = TernarySplayNetwork(keys, requests, seed=seed)
        sender, receiver = requests[-1]
        if sender != receiver:
            assert network._search(receiver).parent is network._search(sender)


def test_cumulative_costs_and_request_seq():
    requests = [(0, 5), (2, 4), (1, 7), (9, 0)]
    network = TernarySplayNetwork(range(10), requests, seed=0)

    assert network.request_seq == requests
    assert_splay_network_counters(network, len(requests))


def test_lca_is_a_common_ancestor_and_does_not_restructure():
    network = TernarySplayNetwork(range(10), seed=3)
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


def test_has_no_public_insert_search_or_request_methods():
    network = TernarySplayNetwork(range(3), [(0, 1)], seed=0)

    assert not hasattr(network, "insert")
    assert not hasattr(network, "search")
    assert not hasattr(network, "request")
