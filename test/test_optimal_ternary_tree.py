import random
from collections import Counter

import pytest

from src.data_structures.optimal_bst import OptimalBinarySearchTree
from src.data_structures.optimal_ternary_tree import OptimalTernaryTree
from src.data_structures.ternary_tree import TernaryTree
from test.helpers import (
    assert_costs_consistent,
    assert_ternary_invariants,
    brute_force_ternary_cost,
    static_cost,
    ternary_depths,
    ternary_nodes,
)


def random_workload(rng, num_keys, num_accesses):
    keys = list(range(1, num_keys + 1))
    return keys, [rng.choice(keys) for _ in range(num_accesses)]


def test_is_a_ternary_tree_containing_all_keys():
    tree = OptimalTernaryTree(range(1, 11), [1, 5, 5, 9, 2])

    assert isinstance(tree, TernaryTree)
    assert_ternary_invariants(tree, range(1, 11))


def test_frequencies_count_the_access_sequence():
    tree = OptimalTernaryTree([1, 2, 3], [2, 2, 3])

    assert tree.frequencies == Counter({2: 2, 3: 1})


def test_access_sequence_is_evaluated_in_the_constructor():
    accesses = [1, 2, 3, 2, 2]
    tree = OptimalTernaryTree([1, 2, 3], accesses)

    assert_costs_consistent(tree, accesses)


def test_up_to_four_keys_fit_around_one_root():
    tree = OptimalTernaryTree([1, 2, 3, 4], [1, 2, 3, 4, 2, 2])

    assert tree.root.key == 2
    assert tree.total_search_cost == 3 + 3 * 2
    assert max(ternary_depths(tree.root).values()) == 2


def test_most_frequent_key_is_the_root_for_three_keys():
    tree = OptimalTernaryTree([1, 2, 3], [3, 3, 3, 1, 2])

    assert tree.root.key == 3
    assert tree.total_search_cost == 3 + 2 * 2
    assert max(ternary_depths(tree.root).values()) == 2


def test_keys_are_sorted_before_building():
    shuffled = OptimalTernaryTree([3, 1, 2, 5, 4], [1, 2, 3, 2, 5])
    ordered = OptimalTernaryTree([1, 2, 3, 4, 5], [1, 2, 3, 2, 5])

    assert shuffled.total_search_cost == ordered.total_search_cost


def test_total_search_cost_matches_the_realised_search_cost():
    rng = random.Random(0)

    for _ in range(20):
        keys, accesses = random_workload(rng, rng.randint(3, 15), 80)
        tree = OptimalTernaryTree(keys, accesses)

        assert tree.total_search_cost == static_cost(
            ternary_depths(tree.root), accesses
        )
        assert_ternary_invariants(tree, keys)


def test_total_search_cost_matches_brute_force_over_all_ternary_trees():
    rng = random.Random(1)

    for _ in range(25):
        keys, accesses = random_workload(rng, rng.randint(3, 7), 30)
        tree = OptimalTernaryTree(keys, accesses)
        weights = tuple(tree.frequencies[key] for key in keys)

        assert tree.total_search_cost == brute_force_ternary_cost(weights)


def test_optimal_ternary_is_no_worse_than_random_ternary_trees():
    rng = random.Random(2)
    keys, accesses = random_workload(rng, 30, 300)
    optimal = OptimalTernaryTree(keys, accesses)

    for seed in range(30):
        other = TernaryTree(
            keys, insertion_strategy="random", access_seq=accesses, seed=seed
        )
        assert optimal.total_search_cost <= other.total_search_cost


def test_optimal_ternary_is_no_worse_than_optimal_bst():
    rng = random.Random(3)

    for _ in range(10):
        keys, accesses = random_workload(rng, rng.randint(3, 20), 100)

        assert (
            OptimalTernaryTree(keys, accesses).total_search_cost
            <= OptimalBinarySearchTree(keys, accesses).total_search_cost
        )


def test_uniform_frequencies_give_a_log_base_three_depth():
    tree = OptimalTernaryTree(range(1, 14), list(range(1, 14)))

    assert max(ternary_depths(tree.root).values()) == 3


def test_every_node_has_at_most_three_children_and_a_valid_range():
    rng = random.Random(4)
    keys, accesses = random_workload(rng, 40, 200)
    tree = OptimalTernaryTree(keys, accesses)

    assert all(node.num_children <= 3 for node in ternary_nodes(tree.root))
    assert_ternary_invariants(tree, keys)


def test_dp_tables_have_the_expected_shape():
    costs, tree_choice, split_choice = OptimalTernaryTree._optimal_tree_dp(
        [1, 2, 3, 4]
    )

    assert len(costs) == len(tree_choice) == len(split_choice) == 4
    assert all(len(row) == 4 for row in costs)
    assert all(len(cell) == 4 for row in costs for cell in row)


def test_dp_single_key_cost_is_its_frequency():
    costs, tree_choice, _ = OptimalTernaryTree._optimal_tree_dp([6])

    assert costs[0][0][1] == 6
    assert tree_choice[0][0] == (0, 0, 0)


def test_dp_tree_cost_matches_brute_force_for_uniform_weights():
    costs, _, _ = OptimalTernaryTree._optimal_tree_dp([1] * 5)

    assert costs[0][4][1] == brute_force_ternary_cost((1,) * 5)


@pytest.mark.parametrize("num_keys", [3, 4, 5, 10, 50])
def test_various_sizes_are_consistent(num_keys):
    rng = random.Random(num_keys)
    keys, accesses = random_workload(rng, num_keys, 100)
    tree = OptimalTernaryTree(keys, accesses)

    assert_costs_consistent(tree, accesses)
