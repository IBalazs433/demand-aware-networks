import random
from collections import Counter

import pytest

from src.data_structures.bst import BinarySearchTree
from src.data_structures.optimal_bst import OptimalBinarySearchTree
from test.helpers import (
    assert_bst_invariants,
    assert_costs_consistent,
    brute_force_bst_cost,
    bst_depths,
    static_cost,
)


def random_workload(rng, num_keys, num_accesses):
    keys = list(range(1, num_keys + 1))
    return keys, [rng.choice(keys) for _ in range(num_accesses)]


def test_is_a_binary_search_tree_with_all_keys():
    tree = OptimalBinarySearchTree(range(1, 8), [4, 4, 2, 6, 1])

    assert isinstance(tree, BinarySearchTree)
    assert_bst_invariants(tree, range(1, 8))


def test_most_frequent_key_is_the_root_for_three_keys():
    tree = OptimalBinarySearchTree([1, 2, 3], [3, 3, 3, 1, 2])

    assert tree.root.key == 3


def test_frequencies_count_the_access_sequence():
    tree = OptimalBinarySearchTree([1, 2, 3], [2, 2, 3])

    assert tree.frequencies == Counter({2: 2, 3: 1})


def test_keys_are_sorted_before_building():
    shuffled = OptimalBinarySearchTree([3, 1, 2], [1, 2, 3, 2])
    ordered = OptimalBinarySearchTree([1, 2, 3], [1, 2, 3, 2])

    assert shuffled.total_search_cost == ordered.total_search_cost


def test_access_sequence_is_evaluated_in_the_constructor():
    accesses = [1, 2, 3, 2, 2]
    tree = OptimalBinarySearchTree([1, 2, 3], accesses)

    assert_costs_consistent(tree, accesses)


def test_total_search_cost_matches_the_realised_search_cost():
    rng = random.Random(0)

    for _ in range(20):
        keys, accesses = random_workload(rng, rng.randint(3, 12), 60)
        tree = OptimalBinarySearchTree(keys, accesses)

        assert tree.total_search_cost == static_cost(
            bst_depths(tree.root), accesses
        )


def test_total_search_cost_matches_brute_force_over_all_bsts():
    rng = random.Random(1)

    for _ in range(25):
        keys, accesses = random_workload(rng, rng.randint(3, 8), 40)
        tree = OptimalBinarySearchTree(keys, accesses)
        weights = tuple(tree.frequencies[key] for key in keys)

        assert tree.total_search_cost == brute_force_bst_cost(weights)


def test_optimal_tree_is_no_worse_than_any_random_bst():
    rng = random.Random(2)
    keys, accesses = random_workload(rng, 15, 150)
    optimal = OptimalBinarySearchTree(keys, accesses)

    for seed in range(30):
        other = BinarySearchTree(
            keys, insertion_strategy="random", access_seq=accesses, seed=seed
        )
        assert optimal.total_search_cost <= other.total_search_cost


def test_zero_frequency_keys_are_still_present():
    tree = OptimalBinarySearchTree(range(1, 6), [3, 3])

    assert_bst_invariants(tree, range(1, 6))
    assert tree.root.key == 3


def test_uniform_frequencies_give_a_balanced_tree():
    tree = OptimalBinarySearchTree(range(1, 8), list(range(1, 8)))

    assert max(bst_depths(tree.root).values()) == 3
    assert tree.total_search_cost == 1 + 2 * 2 + 4 * 3


def test_dp_returns_roots_for_every_interval():
    roots = OptimalBinarySearchTree._optimal_bst_dp([1, 5, 1])

    assert len(roots) == 3
    assert all(len(row) == 3 for row in roots)
    assert roots[0][2] == 1


def test_dp_root_of_one_interval_with_a_single_key():
    roots = OptimalBinarySearchTree._optimal_bst_dp([4])

    assert roots == [[0]]

def test_insertion_order_is_preorder_of_the_chosen_roots():
    roots = OptimalBinarySearchTree._optimal_bst_dp([1, 5, 1])
    order = OptimalBinarySearchTree._insertion_order([1, 2, 3], roots, 0, 2)

    assert order == [2, 1, 3]


def test_insertion_order_of_empty_interval_is_empty():
    assert OptimalBinarySearchTree._insertion_order([], [], 0, -1) == []


@pytest.mark.parametrize("num_keys", [3, 4, 5, 30])
def test_cumulative_costs_are_consistent_for_various_sizes(num_keys):
    rng = random.Random(num_keys)
    keys, accesses = random_workload(rng, num_keys, 100)
    tree = OptimalBinarySearchTree(keys, accesses)

    assert_costs_consistent(tree, accesses)
