import pytest

from src.data_structures import KAryOptimalSearchTree
from src.data_structures.optimal_ternary_tree import OptimalTernaryTree


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_dp_tables_handle_single_and_impossible_forests(k):
    costs, choices, splits = KAryOptimalSearchTree._optimal_kary_tree_dp([6], k)

    assert costs[0][0][1] == 6
    assert costs[0][0][2:] == [float("inf")] * (k - 1)
    assert choices[0][0] == (0, 0, 0)
    assert splits[0][0] == [None] * (k + 1)


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_tree_uses_requested_arity_and_dp_cost(k):
    accesses = [1, 2, 3, 4, 5, 3, 3]
    tree = KAryOptimalSearchTree([5, 1, 4, 2, 3], accesses, k=k)

    assert tree.k == k
    assert len(tree.root.children) == k
    assert tree.total_search_cost == tree.dp_cost[0][4][1]
    assert len(tree.cumulative_search_costs) == len(accesses)


def test_optimal_kary_tree_rejects_invalid_arity():
    with pytest.raises(ValueError, match="k must be at least 1"):
        KAryOptimalSearchTree([1, 2], [1], k=0)


def test_optimal_kary_tree_handles_empty_keys():
    tree = KAryOptimalSearchTree([], [])

    assert tree.root is None
    assert tree.dp_cost == []
    assert tree.tree_choice == []
    assert tree.split_choice == []


@pytest.mark.parametrize("frequencies", [[0, 0, 0], [1, 5, 2, 4], [6]])
def test_ternary_dp_agrees_with_existing_implementation(frequencies):
    assert KAryOptimalSearchTree._optimal_kary_tree_dp(frequencies, 3) == (
        OptimalTernaryTree._optimal_tree_dp(frequencies)
    )
