import pytest

from src.data_structures.optimal_kary_tree import OptimalKaryTree
from src.data_structures.optimal_ternary_tree import OptimalTernaryTree


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_dp_tables_handle_single_and_impossible_forests(k):
    costs, choices, splits = OptimalKaryTree._optimal_kary_tree_dp([6], k)

    assert costs[0][0][1] == 6
    assert costs[0][0][2:] == [float("inf")] * (k - 1)
    assert choices[0][0] == (0, 0, 0)
    assert splits[0][0] == [None] * (k + 1)


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_tree_uses_requested_arity_and_dp_cost(k):
    accesses = [1, 2, 3, 4, 5, 3, 3]
    tree = OptimalKaryTree([5, 1, 4, 2, 3], accesses, k=k)

    assert tree.k == k
    assert len(tree.root.children) == k
    assert tree.total_search_cost == tree.dp_cost[0][4][1]
    assert len(tree.cumulative_search_costs) == len(accesses)


@pytest.mark.parametrize("frequencies", [[0, 0, 0], [1, 5, 2, 4], [6]])
def test_ternary_dp_agrees_with_existing_implementation(frequencies):
    assert OptimalKaryTree._optimal_kary_tree_dp(frequencies, 3) == (
        OptimalTernaryTree._optimal_tree_dp(frequencies)
    )
