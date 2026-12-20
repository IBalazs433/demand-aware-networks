"""Cross-structure workload tests for unique keys in the range 1..n."""

import random

import pytest

from src.data_structures import BinarySearchTree
from src.data_structures import BinaryOptimalSearchTree
from src.data_structures import BinarySplayTree
from test.helpers import (
    assert_bst_invariants,
    bst_depths,
)


STRUCTURES = (
    "bst",
    "splay",
    "optimal_bst",
)


def build_tree(structure, keys, access_seq=(), seed=0):
    if structure == "bst":
        return BinarySearchTree(
            keys, access_seq, insertion_strategy="random", seed=seed
        )
    if structure == "splay":
        return BinarySplayTree(keys, access_seq, insertion_strategy="random", seed=seed)
    if structure == "optimal_bst":
        return BinaryOptimalSearchTree(keys, access_seq)
    raise AssertionError(f"Unknown structure: {structure}")


def workload_sequences(num_keys):
    keys = list(range(1, num_keys + 1))
    alternating = []
    low, high = 0, num_keys - 1
    while low <= high:
        alternating.append(keys[low])
        low += 1
        if low <= high:
            alternating.append(keys[high])
            high -= 1

    rng = random.Random(num_keys)
    repeated_hot_key = keys + [keys[num_keys // 2]] * (3 * num_keys)
    mixed = keys + [rng.choice(keys) for _ in range(4 * num_keys)]
    return {
        "ascending": keys,
        "descending": list(reversed(keys)),
        "alternating_extremes": alternating,
        "repeated_hot_key": repeated_hot_key,
        "mixed_repeated": mixed,
    }


def assert_structure_invariants(tree, structure, keys):
    assert_bst_invariants(tree, keys)


def tree_shape(root, structure):
    if root is None:
        return None
    return (
        root.key,
        tree_shape(root.left, structure),
        tree_shape(root.right, structure),
    )


@pytest.mark.parametrize("structure", STRUCTURES)
@pytest.mark.parametrize("num_keys", [3, 4, 17])
@pytest.mark.parametrize(
    "workload_name",
    [
        "ascending",
        "descending",
        "alternating_extremes",
        "repeated_hot_key",
        "mixed_repeated",
    ],
)
def test_full_key_workloads_preserve_invariants_and_report_exact_costs(
    structure, num_keys, workload_name
):
    keys = list(range(1, num_keys + 1))
    access_seq = workload_sequences(num_keys)[workload_name]
    assert set(access_seq) == set(keys)
    assert all(key in keys for key in access_seq)

    tree = build_tree(structure, keys, access_seq, seed=13)
    assert_structure_invariants(tree, structure, keys)
    assert len(tree.cumulative_search_costs) == len(access_seq)
    assert tree.cumulative_search_costs[-1] == tree.total_search_cost

    if structure == "optimal_bst":
        depths = bst_depths(tree.root)
        expected_costs = []
        total = 0
        for key in access_seq:
            total += depths[key]
            expected_costs.append(total)

        assert tree.cumulative_search_costs == expected_costs
        assert tree.total_search_cost == expected_costs[-1]
        return

    replay = build_tree(structure, keys, seed=13)
    replay_costs = []
    for key in access_seq:
        depths = bst_depths(replay.root)
        previous_cost = replay.total_search_cost

        found = replay._search(key)

        assert found is not None and found.key == key
        assert replay.total_search_cost - previous_cost == depths[key]
        replay_costs.append(replay.total_search_cost)
        assert_structure_invariants(replay, structure, keys)

        if structure == "splay":
            assert replay.root.key == key
            assert replay.root.parent is None

    assert tree.cumulative_search_costs == replay_costs
    assert tree_shape(tree.root, structure) == tree_shape(replay.root, structure)
