from copy import deepcopy
from functools import lru_cache
from itertools import combinations, product

import pytest

from src.distributed_networks.distributed_splay_network import DistributedBinarySplayTreeNetwork
from src.distributed_networks.distributed_ternary_splay_network import (
    DistributedTernarySplayNetwork,
)
from src.distributed_networks.distributed_kary_splay_network import (
    DistributedKArySplayTreeNetwork,
)
from test.distributed_networks.test_distributed_rounds import topology
from test.helpers import assert_bst_invariants, bst_nodes


@lru_cache(None)
def insertion_orders(keys):
    """One insertion order for every BST shape over these keys."""
    if not keys:
        return ((),)
    return tuple(
        (root, *left, *right)
        for index, root in enumerate(keys)
        for left, right in product(
            insertion_orders(keys[:index]), insertion_orders(keys[index + 1:])
        )
    )


def snapshot(network):
    return {
        node.key: (
            node.parent.key if node.parent else None,
            node.left.key if node.left else None,
            node.right.key if node.right else None,
            node.smallest,
            node.largest,
        )
        for node in bst_nodes(network.root)
    }


def possible_steps(network):
    nodes = bst_nodes(network.root)
    for node, other in product(nodes, repeat=2):
        if node is other or network._adjacent(node, other):
            continue
        lca = network._lca(node, other)
        if node is lca:
            continue
        yield node, other, lca, set(network._cluster(node, other, lca))


@pytest.mark.parametrize(
    ("keys", "node_key", "other_key", "kind", "cluster_keys"),
    [
        ((4, 2, 6), 2, 6, "zig", {2, 4}),
        ((8, 4, 12, 2), 2, 12, "zig-zig", {2, 4, 8}),
        ((8, 4, 12, 6), 6, 12, "zig-zag", {4, 6, 8}),
        ((16, 8, 24, 4, 12, 2), 2, 12, "zig-zig", {2, 4, 8, 16}),
    ],
)
def test_binary_cluster_matches_child_link_changes(
    keys, node_key, other_key, kind, cluster_keys,
):
    network = DistributedBinarySplayTreeNetwork(keys, insertion_strategy="fixed")
    node, other = network._search(node_key), network._search(other_key)
    lca = network._lca(node, other)
    if network._is_zig(node, other, lca):
        actual_kind = "zig"
    elif node.is_left_child == node.parent.is_left_child:
        actual_kind = "zig-zig"
    else:
        actual_kind = "zig-zag"
    assert actual_kind == kind
    cluster = {member.key for member in network._cluster(node, other, lca)}
    before = snapshot(network)
    network._step(node, other, lca)
    after = snapshot(network)
    changed_children = {key for key in before if before[key][1:3] != after[key][1:3]}

    assert cluster == cluster_keys
    assert changed_children == cluster
    assert_bst_invariants(network, keys)


def test_binary_clusters_cover_child_link_changes_for_all_small_bst_shapes():
    cases = 0
    for keys in insertion_orders(tuple(range(6))):
        original = DistributedBinarySplayTreeNetwork(keys, insertion_strategy="fixed")
        for node, other, _, cluster in possible_steps(original):
            network = deepcopy(original)
            node_copy = network._search(node.key)
            other_copy = network._search(other.key)
            before = snapshot(network)
            network._step(node_copy, other_copy, network._lca(node_copy, other_copy))
            after = snapshot(network)
            changed = {key for key in before if before[key][1:3] != after[key][1:3]}
            assert changed == {member.key for member in cluster}
            assert_bst_invariants(network, keys)
            cases += 1
    assert cases > 1000


def test_transferred_subtree_parent_changes_outside_binary_cluster():
    network = DistributedBinarySplayTreeNetwork((8, 4, 12, 6), insertion_strategy="fixed")
    node, other = network._search(4), network._search(12)
    lca = network._lca(node, other)
    cluster = {member.key for member in network._cluster(node, other, lca)}
    before = snapshot(network)
    network._step(node, other, lca)
    after = snapshot(network)

    assert 6 not in cluster
    assert before[6][0] == 4
    assert after[6][0] == 8
    assert {key for key in before if before[key][1:3] != after[key][1:3]} == cluster


def test_disjoint_binary_steps_commute_for_all_seven_node_bst_shapes():
    cases = 0
    for keys in insertion_orders(tuple(range(7))):
        original = DistributedBinarySplayTreeNetwork(keys, insertion_strategy="fixed")
        steps = list(possible_steps(original))
        for first, second in combinations(steps, 2):
            if not first[3].isdisjoint(second[3]):
                continue
            outcomes = []
            for order in ((first, second), (second, first)):
                network = deepcopy(original)
                for node, other, lca, _ in order:
                    network._step(
                        network._search(node.key),
                        network._search(other.key),
                        network._search(lca.key),
                    )
                assert_bst_invariants(network, keys)
                outcomes.append((network.root.key, snapshot(network)))
            assert outcomes[0] == outcomes[1]
            cases += 1
    assert cases > 0


@pytest.mark.parametrize(
    ("network_class", "kwargs"),
    [
        (DistributedTernarySplayNetwork, {}),
        (DistributedKArySplayTreeNetwork, {"k": 2}),
        (DistributedKArySplayTreeNetwork, {"k": 3}),
        (DistributedKArySplayTreeNetwork, {"k": 5}),
    ],
)
def test_disjoint_kary_steps_commute_in_seeded_trees(network_class, kwargs):
    cases = 0
    for seed in range(8):
        original = network_class(range(18), seed=seed, **kwargs)
        nodes = list(topology(original.root))
        steps = []
        for node, other in product(nodes, repeat=2):
            if node is other or original._adjacent(node, other):
                continue
            lca = original._lca(node, other)
            if node is not lca:
                steps.append(
                    (node.key, other.key, lca.key,
                     {member.key for member in original._cluster(node, other, lca)})
                )
        for first, second in combinations(steps, 2):
            if not first[3].isdisjoint(second[3]):
                continue
            outcomes = []
            for order in ((first, second), (second, first)):
                network = deepcopy(original)
                for node_key, other_key, lca_key, _ in order:
                    network._step(
                        network._search(node_key),
                        network._search(other_key),
                        network._search(lca_key),
                    )
                outcomes.append(
                    {
                        node.key: (
                            node.parent.key if node.parent else None,
                            tuple(child.key if child else None for child in node.children),
                            tuple(node.routing_keys),
                        )
                        for node in topology(network.root)
                    }
                )
            assert outcomes[0] == outcomes[1]
            cases += 1
            if cases >= 100:
                break
        if cases >= 100:
            break
    assert cases > 0
