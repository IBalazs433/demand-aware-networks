"""Reproducible cross-workload checks of static and adaptive trees."""

import pytest

from src.data_structures.bst import BinarySearchTree
from src.data_structures.kary_splay_tree import KarySplayTree
from src.data_structures.kary_tree import KaryTree
from src.data_structures.optimal_bst import OptimalBinarySearchTree
from src.data_structures.optimal_kary_tree import OptimalKaryTree
from src.data_structures.optimal_ternary_tree import OptimalTernaryTree
from src.data_structures.splay_tree import SplayTree
from src.data_structures.ternary_splay_tree import TernarySplayTree
from src.data_structures.ternary_tree import TernaryTree
from src.workloads.hot_set import generate_hot_set_workload
from src.workloads.temporal import generate_temporal_workload
from src.workloads.uniform import generate_uniform_workload
from test.helpers import assert_bst_invariants, assert_ternary_invariants
from test.test_kary_algorithms import check_tree


def workload(name, seed, n=10, length=40):
    kwargs = dict(num_nodes=n, num_requests=length, dim=1, seed=seed)
    if name == "uniform":
        values = generate_uniform_workload(**kwargs)
    elif name == "hot_set":
        values = generate_hot_set_workload(
            **kwargs, hot_set_frac=0.2, hot_set_prob=0.8
        )
    elif name == "temporal":
        values = generate_temporal_workload(**kwargs, repeat_prob=0.5)
    else:
        raise ValueError(f"Unknown workload: {name}")
    return (values + 1).tolist()


@pytest.mark.parametrize("name", ["uniform", "hot_set", "temporal"])
@pytest.mark.parametrize("input_seed", range(10))
def test_static_optima_and_random_trees(name, input_seed):
    keys = list(range(1, 11))
    accesses = workload(name, input_seed)
    binary = OptimalBinarySearchTree(keys, accesses)
    ternary = OptimalTernaryTree(keys, accesses)
    kary = {k: OptimalKaryTree(keys, accesses, k=k) for k in (2, 3, 5)}

    assert ternary.total_search_cost == kary[3].total_search_cost
    assert kary[5].total_search_cost <= kary[3].total_search_cost
    assert kary[3].total_search_cost <= kary[2].total_search_cost
    assert_bst_invariants(binary, keys)
    assert_ternary_invariants(ternary, keys)
    for k, tree in kary.items():
        check_tree(tree, keys, k)
        assert tree.total_search_cost == tree.dp_cost[0][-1][1]

    for seed in range(10):
        baseline = BinarySearchTree(
            keys, accesses, insertion_strategy="random", seed=seed
        )
        assert_bst_invariants(baseline, keys)
        assert binary.total_search_cost <= baseline.total_search_cost

        baseline = TernaryTree(keys, accesses, seed=seed)
        assert_ternary_invariants(baseline, keys)
        assert ternary.total_search_cost <= baseline.total_search_cost

        for k, optimal in kary.items():
            baseline = KaryTree(keys, accesses, k=k, seed=seed)
            check_tree(baseline, keys, k)
            assert optimal.total_search_cost <= baseline.total_search_cost


@pytest.mark.parametrize("name", ["uniform", "hot_set", "temporal"])
@pytest.mark.parametrize("seed", range(10))
def test_adaptive_workloads_preserve_search_and_rotation_histories(name, seed):
    keys = list(range(1, 11))
    accesses = workload(name, seed)
    trees = [
        (SplayTree(keys, accesses, seed=seed), None),
        (TernarySplayTree(keys, accesses, seed=seed), 3),
        *[(KarySplayTree(keys, accesses, k=k, seed=seed), k) for k in (2, 3, 5)],
    ]
    for tree, k in trees:
        if k is None:
            assert_bst_invariants(tree, keys)
        elif isinstance(tree, TernarySplayTree):
            assert_ternary_invariants(tree, keys)
        else:
            check_tree(tree, keys, k)
        assert tree.root.key == accesses[-1]
        assert len(tree.cumulative_search_costs) == len(accesses)
        assert len(tree.cumulative_rotations) == len(accesses)
        assert tree.cumulative_search_costs[-1] == tree.total_search_cost
        assert tree.cumulative_rotations[-1] == tree.total_rotations
        assert all(
            a <= b for a, b in zip(tree.cumulative_rotations, tree.cumulative_rotations[1:])
        )
