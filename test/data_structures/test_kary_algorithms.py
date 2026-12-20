"""Bounded exhaustive and seeded checks for k-ary algorithms."""

from functools import lru_cache
from itertools import accumulate, combinations, product
import random

import pytest

from src.data_structures import KArySearchTree
from src.data_structures import KArySplayTree
from src.data_structures import KAryOptimalSearchTree
from src.data_structures.optimal_ternary_tree import OptimalTernaryTree
from src.data_structures.ternary_splay_tree import TernarySplayTree
from src.distributed_networks.distributed_kary_splay_network import (
    DistributedKarySplayNetwork,
)
from src.distributed_networks.distributed_ternary_splay_network import (
    DistributedTernarySplayNetwork,
)
from src.networks import KAryTreeNetwork
from src.networks import KArySplayTreeNetwork
from src.networks import OptimalKAryTreeNetwork
from src.networks.optimal_ternary_network import OptimalTernaryTreeNetwork
from src.networks.ternary_splay_network import TernarySplayNetwork
from test.helpers import assert_splay_network_counters


@lru_cache(None)
def shapes(start, end, k):
    if start > end:
        return (None,)
    return tuple(
        (root, left + right)
        for root in range(start, end + 1)
        for left_count in range(k + 1)
        for right_count in range(k - left_count + 1)
        for left, right in product(
            forests(start, root - 1, left_count, k),
            forests(root + 1, end, right_count, k),
        )
    )


@lru_cache(None)
def forests(start, end, count, k):
    if count == 0:
        return ((),) if start > end else ()
    if count > end - start + 1:
        return ()
    result = []
    for cuts in combinations(range(start + 1, end + 1), count - 1):
        bounds = (start, *cuts, end + 1)
        result.extend(product(*(
            shapes(bounds[i], bounds[i + 1] - 1, k) for i in range(count)
        )))
    return tuple(result)


def metrics(n, k):
    """Enumerate all ordered routing trees, independently of the DP."""
    for root in range(1, n + 1):
        for left_count in range(k + 1):
            for right_count in range(k - left_count + 1):
                for left, right in product(
                    forests(1, root - 1, left_count, k),
                    forests(root + 1, n, right_count, k),
                ):
                    parents, depths = {}, {}

                    def visit(node, parent, depth):
                        key, children = node
                        parents[key], depths[key] = parent, depth
                        for child in children:
                            visit(child, key, depth + 1)

                    visit((root, left + right), None, 1)
                    distances = {}
                    for a, b in product(range(1, n + 1), repeat=2):
                        ancestors = {}
                        node, length = a, 0
                        while node is not None:
                            ancestors[node] = length
                            node, length = parents[node], length + 1
                        node, length = b, 0
                        while node not in ancestors:
                            node, length = parents[node], length + 1
                        distances[a, b] = length + ancestors[node]
                    yield depths, distances


def check_tree(tree, keys, k):
    seen = set()

    def visit(node, parent, lower, upper):
        if node is None:
            return
        assert node not in seen
        seen.add(node)
        assert node.parent is parent
        assert len(node.children) == k
        assert len(node.routing_keys) == k - 1
        assert node.routing_keys == sorted(node.routing_keys)
        assert lower <= node.key < upper
        bounds = [lower, *node.routing_keys, upper]
        for index, child in enumerate(node.children):
            visit(child, node, bounds[index], bounds[index + 1])

    visit(tree.root, None, float("-inf"), float("inf"))
    assert {node.key for node in seen} == set(keys)
    for key in keys:
        node = tree.root
        while node is not None and node.key != key:
            node = node.children[node.child_index_for(key)]
        assert node is not None
    return seen


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_forest_dp_matches_enumerated_shapes_for_every_interval(k):
    frequencies = [1, 4, 0, 2, 3]
    costs, _, _ = KAryOptimalSearchTree._optimal_kary_tree_dp(frequencies, k)

    def tree_cost(shape, depth):
        root, children = shape
        return frequencies[root] * depth + sum(
            tree_cost(child, depth + 1) for child in children
        )

    for start in range(len(frequencies)):
        for end in range(start, len(frequencies)):
            for count in range(1, k + 1):
                expected = min(
                    (sum(tree_cost(tree, 1) for tree in forest)
                     for forest in forests(start, end, count, k)),
                    default=float("inf"),
                )
                assert costs[start][end][count] == expected


@pytest.mark.parametrize("k", [2, 3, 4, 5])
@pytest.mark.parametrize("n", [3, 4, 5])
def test_exhaustive_static_tree_optimality(k, n):
    keys = list(range(1, n + 1))
    all_metrics = list(metrics(n, k))
    for access in product(keys, repeat=3):
        tree = KAryOptimalSearchTree(keys, access, k=k)
        check_tree(tree, keys, k)
        assert tree.dp_cost[0][-1][1] == tree.total_search_cost == min(
            sum(depth[key] for key in access) for depth, _ in all_metrics
        )
        if k == 3:
            assert (
                tree.total_search_cost
                == OptimalTernaryTree(keys, access).total_search_cost
            )


@pytest.mark.parametrize("k", [2, 3, 4, 5])
@pytest.mark.parametrize("n", [3, 4, 5])
def test_exhaustive_static_network_optimality(k, n):
    keys = list(range(n))
    all_metrics = list(metrics(n, k))
    pairs = [(a, b) for a, b in product(keys, repeat=2) if a != b]
    for requests in product(pairs, repeat=2):
        network = OptimalKAryTreeNetwork(keys, requests, k=k)
        check_tree(network, keys, k)
        assert network.total_communication_cost == min(
            sum(dist[sender + 1, receiver + 1] for sender, receiver in requests)
            for _, dist in all_metrics
        )
        if k == 3:
            assert network.total_communication_cost == OptimalTernaryTreeNetwork(
                keys, requests
            ).total_communication_cost


@pytest.mark.parametrize("k", [2, 3, 4, 5, 7])
@pytest.mark.parametrize("seed", range(6))
def test_random_accesses_preserve_invariants(k, seed):
    rng = random.Random(seed)
    keys = list(range(1, 21))
    accesses = [rng.choice(keys) for _ in range(80)]
    tree = KArySplayTree(keys, k=k, seed=seed)
    for key in accesses:
        node = tree.root
        depth = 1
        while node.key != key:
            node = node.children[node.child_index_for(key)]
            depth += 1
        before = tree.total_search_cost
        assert tree._search(key).key == key
        assert tree.total_search_cost - before == depth
        assert tree.root.key == key
        check_tree(tree, keys, k)


@pytest.mark.parametrize("k", [2, 3, 4, 5, 7])
@pytest.mark.parametrize("seed", range(6))
def test_random_requests_preserve_invariants(k, seed):
    rng = random.Random(seed)
    keys = list(range(20))
    _ = [rng.choice(keys) for _ in range(80)]
    requests = [tuple(rng.sample(keys, 2)) for _ in range(50)]
    network = KArySplayTreeNetwork(keys, k=k, seed=seed)
    for sender, receiver in requests:
        before = network.total_rotations
        result = network._request(sender, receiver)
        assert result == (network._search(sender), network._search(receiver))
        assert network.total_rotations >= before
        assert network._search(receiver).parent is network._search(sender)
        check_tree(network, keys, k)

    assert_splay_network_counters(network, len(requests))
    distributed = DistributedKarySplayNetwork(keys, requests, k=k, seed=seed)
    nodes = check_tree(distributed, keys, k)
    assert distributed.total_communication_cost == distributed.total_rotations + sum(
        a != b for a, b in requests
    )
    assert distributed.cumulative_communication_costs[-1] == distributed.total_communication_cost
    assert len(distributed.active_requests_per_round) == distributed.rounds
    assert len(distributed.progressed_requests_per_round) == distributed.rounds
    for node in nodes:
        descendants = set()
        stack = [node]
        while stack:
            child = stack.pop()
            descendants.add(child.key)
            stack.extend(c for c in child.children if c is not None)
        assert {key for key in keys if node.routes_to(key)} == descendants


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_static_tree_and_network_costs(k):
    keys = list(range(10))
    accesses = [0, 9, 3, 3, 6]
    requests = [(0, 9), (3, 4), (6, 1), (9, 0)]
    tree = KArySearchTree(keys, accesses, k=k, seed=3)
    check_tree(tree, keys, k)
    depths = {}
    stack = [(tree.root, 1)]
    while stack:
        node, depth = stack.pop()
        depths[node.key] = depth
        stack.extend((child, depth + 1) for child in node.children if child)
    assert tree.cumulative_search_costs == list(accumulate(depths[key] for key in accesses))
    network = KAryTreeNetwork(keys, requests, k=k, seed=3)
    nodes = check_tree(network, keys, k)
    by_key = {node.key: node for node in nodes}
    distances = []
    for sender, receiver in requests:
        ancestors = {}
        node, depth = by_key[sender], 0
        while node is not None:
            ancestors[node] = depth
            node, depth = node.parent, depth + 1
        node, depth = by_key[receiver], 0
        while node not in ancestors:
            node, depth = node.parent, depth + 1
        distances.append(depth + ancestors[node])
    assert network.cumulative_communication_costs == list(accumulate(distances))
    optimal = OptimalKAryTreeNetwork(keys, requests, k=k)
    assert optimal.total_communication_cost <= network.total_communication_cost
    assert KAryOptimalSearchTree(keys, accesses, k=k).total_search_cost <= tree.total_search_cost


def test_fixed_construction_requires_reconstruction_choices():
    with pytest.raises(ValueError, match="tree_choice is required"):
        KArySearchTree([1, 2], insertion_strategy="fixed", split_choice=[])

    with pytest.raises(ValueError, match="split_choice is required"):
        KArySearchTree([1, 2], insertion_strategy="fixed", tree_choice=[])


def test_empty_kary_search_tree_inputs_are_handled_consistently():
    random_tree = KArySearchTree([], access_seq=[], k=3)
    fixed_tree = KArySearchTree(
        [], access_seq=[], k=3,
        insertion_strategy="fixed", tree_choice=[], split_choice=[],
    )

    assert random_tree.root is None
    assert fixed_tree.root is None
    assert random_tree.cumulative_search_costs == []
    assert fixed_tree.cumulative_search_costs == []


def test_kary_search_tree_rejects_invalid_arity():
    with pytest.raises(ValueError, match="k must be at least 1"):
        KArySearchTree([1, 2], k=0)


@pytest.mark.parametrize("k", [2, 3, 4, 5])
@pytest.mark.parametrize("n,length", [(3, 3), (4, 2)])
@pytest.mark.parametrize("network_class", [KArySplayTreeNetwork, DistributedKarySplayNetwork])
def test_exhaustive_adaptive_and_distributed_requests(k, n, length, network_class):
    keys = list(range(n))
    pairs = [(a, b) for a, b in product(keys, repeat=2) if a != b]
    for requests in product(pairs, repeat=length):
        network = network_class(keys, requests, k=k, seed=0)
        check_tree(network, keys, k)
        if isinstance(network, DistributedKarySplayNetwork):
            assert network.total_communication_cost - network.total_rotations == length
        else:
            assert_splay_network_counters(network, length)
        assert len(network.cumulative_communication_costs) == length
        assert network.cumulative_communication_costs == sorted(
            network.cumulative_communication_costs
        )
        assert network.cumulative_communication_costs[-1] == network.total_communication_cost
        if isinstance(network, DistributedKarySplayNetwork):
            assert len(network.active_requests_per_round) == network.rounds
            assert len(network.progressed_requests_per_round) == network.rounds
            assert all(
                0 <= progressed <= active
                for active, progressed in zip(
                    network.active_requests_per_round,
                    network.progressed_requests_per_round,
                )
            )


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_distributed_requests_arrive_in_order(k):
    keys = list(range(9))
    requests = [(0, 8), (2, 6), (1, 3)]
    network = DistributedKarySplayNetwork(keys, requests, k=k, seed=1)
    assert network.active_requests_per_round[0] == 1
    assert network.total_communication_cost == network.total_rotations + len(requests)
    check_tree(network, keys, k)


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_exhaustive_indexed_requests(k):
    keys = [0, 1, 2]
    pairs = [(a, b) for a, b in product(keys, repeat=2) if a != b]
    for requests in product(pairs, repeat=2):
        network = DistributedKarySplayNetwork(
            keys, requests, k=k, seed=0
        )
        check_tree(network, keys, k)
        assert network.total_communication_cost == network.total_rotations + sum(
            sender != receiver for sender, receiver in requests
        )
        assert len(network.cumulative_communication_costs) == 2
        assert network.cumulative_communication_costs[-1] == network.total_communication_cost
        assert all(
            0 <= progressed <= active
            for active, progressed in zip(
                network.active_requests_per_round,
                network.progressed_requests_per_round,
            )
        )


def shape(node):
    if node is None:
        return None
    return node.key, tuple(node.routing_keys), tuple(shape(c) for c in node.children)


@pytest.mark.parametrize("seed", range(8))
def test_three_ary_splay_matches_ternary_from_same_fixed_tree(seed):
    rng = random.Random(seed)
    keys = list(range(1, 16))
    accesses = [rng.choice(keys) for _ in range(50)]
    fixed = OptimalTernaryTree(keys, accesses)
    options = dict(
        insertion_strategy="fixed", tree_choice=fixed.tree_choice,
        split_choice=fixed.split_choice,
    )
    generic_tree = KArySplayTree(keys, accesses, k=3, **options)
    ternary_tree = TernarySplayTree(keys, accesses, **options)
    assert generic_tree.cumulative_search_costs == ternary_tree.cumulative_search_costs
    assert generic_tree.total_rotations == ternary_tree.total_rotations
    assert shape(generic_tree.root) == shape(ternary_tree.root)


@pytest.mark.parametrize("seed", range(8))
def test_three_ary_splay_network_matches_ternary_from_same_fixed_tree(seed):
    rng = random.Random(seed)
    keys = list(range(15))
    accesses = [rng.choice(keys) for _ in range(50)]
    requests = [tuple(rng.sample(keys, 2)) for _ in range(40)]
    fixed = OptimalTernaryTree(keys, accesses)
    options = dict(
        insertion_strategy="fixed", tree_choice=fixed.tree_choice,
        split_choice=fixed.split_choice,
    )
    generic_net = KArySplayTreeNetwork(keys, requests, k=3, **options)
    ternary_net = TernarySplayNetwork(keys, requests, **options)
    assert generic_net.cumulative_communication_costs == ternary_net.cumulative_communication_costs
    assert generic_net.total_rotations == ternary_net.total_rotations
    assert shape(generic_net.root) == shape(ternary_net.root)

    generic_distributed = DistributedKarySplayNetwork(keys, requests, k=3, **options)
    ternary_distributed = DistributedTernarySplayNetwork(keys, requests, **options)
    assert generic_distributed.cumulative_communication_costs == (
        ternary_distributed.cumulative_communication_costs
    )
    assert generic_distributed.active_requests_per_round == (
        ternary_distributed.active_requests_per_round
    )
    assert generic_distributed.progressed_requests_per_round == (
        ternary_distributed.progressed_requests_per_round
    )
    assert shape(generic_distributed.root) == shape(ternary_distributed.root)
