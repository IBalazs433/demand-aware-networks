"""Exhaustive small-instance checks; optimality here means a static tree."""

from functools import lru_cache
from itertools import accumulate, combinations, product

import pytest

from src.data_structures.bst import BinarySearchTree
from src.data_structures.optimal_bst import OptimalBinarySearchTree
from src.data_structures.optimal_ternary_tree import OptimalTernaryTree
from src.data_structures.splay_tree import SplayTree
from src.data_structures.ternary_splay_tree import TernarySplayTree
from src.data_structures.ternary_tree import TernaryTree
from src.distributed_networks.distributed_splay_network import DistributedSplayNetwork
from src.distributed_networks.distributed_ternary_splay_network import (
    DistributedTernarySplayNetwork,
)
from src.networks.bst_network import BinarySearchTreeNetwork
from src.networks.optimal_bst_network import OptimalBinarySearchTreeNetwork
from src.networks.optimal_ternary_network import OptimalTernaryTreeNetwork
from src.networks.splaynet import SplayNetwork
from src.networks.ternary_network import TernaryTreeNetwork
from src.networks.ternary_splay_network import TernarySplayNetwork
from test.helpers import (
    assert_bst_invariants,
    assert_ternary_invariants,
    assert_splay_network_counters,
    bst_depths,
    bst_nodes,
    ternary_depths,
    ternary_nodes,
)


@lru_cache(None)
def shapes(start, end, arity):
    """Enumerate ordered trees independently of the implementations' DPs."""
    if start > end:
        return (None,)
    result = []
    for root in range(start, end + 1):
        if arity == 2:
            for left, right in product(
                shapes(start, root - 1, arity), shapes(root + 1, end, arity)
            ):
                result.append((root, tuple(c for c in (left, right) if c)))
        else:
            for left_count in range(arity + 1):
                for right_count in range(arity - left_count + 1):
                    for left, right in product(
                        forests(start, root - 1, left_count, arity),
                        forests(root + 1, end, right_count, arity),
                    ):
                        result.append((root, left + right))
    return tuple(result)


@lru_cache(None)
def forests(start, end, count, arity):
    if count == 0:
        return ((),) if start > end else ()
    if count > end - start + 1:
        return ()
    result = []
    for cuts in combinations(range(start + 1, end + 1), count - 1):
        bounds = (start, *cuts, end + 1)
        groups = [
            shapes(bounds[i], bounds[i + 1] - 1, arity)
            for i in range(count)
        ]
        result.extend(product(*groups))
    return tuple(result)


@lru_cache(None)
def shape_metrics(n, arity):
    metrics = []
    for shape in shapes(1, n, arity):
        parents = {}
        depths = {}

        def visit(node, parent, depth):
            key, children = node
            parents[key] = parent
            depths[key] = depth
            for child in children:
                visit(child, key, depth + 1)

        visit(shape, None, 1)
        distances = {}
        for u, v in product(range(1, n + 1), repeat=2):
            ancestors = {}
            node, distance = u, 0
            while node is not None:
                ancestors[node] = distance
                node, distance = parents[node], distance + 1
            node, distance = v, 0
            while node not in ancestors:
                node, distance = parents[node], distance + 1
            distances[u, v] = distance + ancestors[node]
        metrics.append((depths, distances))
    return metrics


def sequences(items, max_length):
    for length in range(1, max_length + 1):
        yield from product(items, repeat=length)


def check_costs(costs, total, length):
    assert len(costs) == length
    assert costs == sorted(costs)
    assert costs[-1] == total


def tree_distance(root, sender, receiver, nodes):
    by_key = {node.key: node for node in nodes(root)}
    ancestors = {}
    node, steps = by_key[sender], 0
    while node is not None:
        ancestors[node] = steps
        node, steps = node.parent, steps + 1
    node, steps = by_key[receiver], 0
    while node not in ancestors:
        node, steps = node.parent, steps + 1
    return steps + ancestors[node]


@pytest.mark.parametrize(("n", "max_length"), [(3, 5), (4, 4), (5, 3), (6, 2)])
def test_exhaustive_access_sequences(n, max_length):
    keys = list(range(1, n + 1))
    metrics = {arity: shape_metrics(n, arity) for arity in (2, 3)}
    for accesses in sequences(keys, max_length):
        binary = OptimalBinarySearchTree(keys, accesses)
        ternary = OptimalTernaryTree(keys, accesses)
        for tree, arity, invariant, depths in (
            (binary, 2, assert_bst_invariants, bst_depths),
            (ternary, 3, assert_ternary_invariants, ternary_depths),
        ):
            expected = min(
                sum(depth[key] for key in accesses)
                for depth, _ in metrics[arity]
            )
            invariant(tree, keys)
            assert tree.total_search_cost == expected
            assert tree.cumulative_search_costs == list(
                accumulate(depths(tree.root)[key] for key in accesses)
            )
        assert ternary.total_search_cost <= binary.total_search_cost

        for cls, invariant, depth_fn in (
            (BinarySearchTree, assert_bst_invariants, bst_depths),
            (SplayTree, assert_bst_invariants, bst_depths),
            (TernaryTree, assert_ternary_invariants, ternary_depths),
            (TernarySplayTree, assert_ternary_invariants, ternary_depths),
        ):
            tree = cls(keys, insertion_strategy="random", seed=0)
            total = 0
            for key in accesses:
                total += depth_fn(tree.root)[key]
                assert tree._search(key).key == key
                assert tree.total_search_cost == total
                invariant(tree, keys)
                if cls in (SplayTree, TernarySplayTree):
                    assert tree.root.key == key
            check_costs(tree.cumulative_search_costs, total, len(accesses))
            if cls in (BinarySearchTree, TernaryTree):
                optimal = binary if cls is BinarySearchTree else ternary
                assert optimal.total_search_cost <= total


@pytest.mark.parametrize(("n", "max_length"), [(3, 3), (4, 3), (5, 2), (6, 1)])
def test_exhaustive_static_network_optimality(n, max_length):
    keys = list(range(n))
    requests = [(a, b) for a, b in product(keys, repeat=2) if a != b]
    metrics = {arity: shape_metrics(n, arity) for arity in (2, 3)}
    for workload in sequences(requests, max_length):
        binary = OptimalBinarySearchTreeNetwork(keys, workload)
        ternary = OptimalTernaryTreeNetwork(keys, workload)
        for network, arity, invariant, nodes in (
            (binary, 2, assert_bst_invariants, bst_nodes),
            (ternary, 3, assert_ternary_invariants, ternary_nodes),
        ):
            expected = min(
                sum(distances[sender + 1, receiver + 1] for sender, receiver in workload)
                for _, distances in metrics[arity]
            )
            invariant(network, keys)
            check_costs(
                network.cumulative_communication_costs,
                network.total_communication_cost,
                len(workload),
            )
            assert network.total_communication_cost == expected
            assert network.cumulative_communication_costs == list(
                accumulate(
                    tree_distance(network.root, sender, receiver, nodes)
                    for sender, receiver in workload
                )
            )
        assert ternary.total_communication_cost <= binary.total_communication_cost

        for cls, optimal in (
            (BinarySearchTreeNetwork, binary),
            (TernaryTreeNetwork, ternary),
        ):
            network = cls(keys, workload, insertion_strategy="random", seed=0)
            assert optimal.total_communication_cost <= network.total_communication_cost


@pytest.mark.parametrize(("n", "max_length"), [(3, 3), (4, 3), (5, 2)])
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize(
    ("cls", "invariant", "nodes"),
    [
        (SplayNetwork, assert_bst_invariants, bst_nodes),
        (TernarySplayNetwork, assert_ternary_invariants, ternary_nodes),
        (DistributedSplayNetwork, assert_bst_invariants, bst_nodes),
        (DistributedTernarySplayNetwork, assert_ternary_invariants, ternary_nodes),
    ],
)
def test_exhaustive_adaptive_and_distributed_requests(n, max_length, seed, cls, invariant, nodes):
    keys = list(range(n))
    requests = [(a, b) for a, b in product(keys, repeat=2) if a != b]
    for workload in sequences(requests, max_length):
        served = sum(sender != receiver for sender, receiver in workload)
        network = cls(keys, workload, insertion_strategy="random", seed=seed)
        invariant(network, keys)
        check_costs(
            network.cumulative_communication_costs,
            network.total_communication_cost,
            len(workload),
        )
        if hasattr(network, "rounds"):
            assert network.total_communication_cost - network.total_rotations == served
            assert {node.key for node in nodes(network.root)} == set(keys)
            assert len(network.active_requests_per_round) == network.rounds
            assert len(network.progressed_requests_per_round) == network.rounds
            assert all(
                0 <= progressed <= active
                for active, progressed in zip(
                    network.active_requests_per_round,
                    network.progressed_requests_per_round,
                )
            )
            assert sum(network.progressed_requests_per_round) >= served
            if cls is DistributedSplayNetwork:
                for node in nodes(network.root):
                    subtree_keys = [child.key for child in nodes(node)]
                    assert node.smallest == min(subtree_keys)
                    assert node.largest == max(subtree_keys)
            else:
                for node in nodes(network.root):
                    subtree_keys = {child.key for child in nodes(node)}
                    assert {key for key in keys if node.routes_to(key)} == subtree_keys
        else:
            assert_splay_network_counters(network, served)
            replay = cls(keys, insertion_strategy="random", seed=seed)
            for sender, receiver in workload:
                before = replay.total_rotations
                result = replay._request(sender, receiver)
                invariant(replay, keys)
                sender_node = replay._search(sender)
                receiver_node = replay._search(receiver)
                assert result == (sender_node, receiver_node)
                assert replay.total_rotations >= before
                assert receiver_node.parent is sender_node
            assert (
                replay.cumulative_communication_costs
                == network.cumulative_communication_costs
            )
            assert replay.cumulative_rotations == network.cumulative_rotations


def test_static_optimum_does_not_bound_an_adaptive_tree():
    keys = [1, 2, 3]
    accesses = [1, 1, 2, 2]
    static = OptimalBinarySearchTree(keys, accesses)
    adaptive = SplayTree(keys, accesses, insertion_strategy="fixed")

    assert static.total_search_cost == 6
    assert adaptive.total_search_cost == 5


@pytest.mark.parametrize(
    "cls,invariant",
    [
        (DistributedSplayNetwork, assert_bst_invariants),
        (DistributedTernarySplayNetwork, assert_ternary_invariants),
    ],
)
def test_exhaustive_distributed_sequential_arrivals(cls, invariant):
    keys = [0, 1, 2]
    requests = [(a, b) for a, b in product(keys, repeat=2) if a != b]
    for workload in sequences(requests, 2):
        network = cls(
            keys, workload,
            insertion_strategy="random", seed=0,
        )
        served = sum(a != b for a, b in workload)
        invariant(network, keys)
        check_costs(
            network.cumulative_communication_costs,
            network.total_communication_cost,
            len(workload),
        )
        assert network.total_communication_cost == network.total_rotations + served
        assert len(network.active_requests_per_round) == network.rounds
        assert len(network.progressed_requests_per_round) == network.rounds
        assert all(
            progressed <= active
            for active, progressed in zip(
                network.active_requests_per_round,
                network.progressed_requests_per_round,
            )
        )
