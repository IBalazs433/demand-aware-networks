import random

import pytest

from src.data_structures.ternary_tree import TernaryTree
from src.nodes.ternary_node import TernaryNode
from test.helpers import (
    assert_costs_consistent,
    assert_ternary_invariants,
    static_cost,
    ternary_depths,
    ternary_nodes,
)


def tree_shape(node):
    if node is None:
        return None
    return (node.key, tuple(tree_shape(child) for child in node.children))


def three_key_choices():
    """DP-style choices for keys [1, 2, 3] rooted at 2 with two leaf children."""
    tree_choice = [[None] * 3 for _ in range(3)]
    tree_choice[0][0] = (0, 0, 0)
    tree_choice[2][2] = (2, 0, 0)
    tree_choice[0][2] = (1, 1, 1)
    return tree_choice, [[[None] * 4 for _ in range(3)] for _ in range(3)]


def test_fixed_tree_uses_dp_choices_and_evaluates_access_sequence():
    tree_choice, split_choice = three_key_choices()
    tree = TernaryTree(
        (1, 2, 3),
        access_seq=(1, 2, 3, 3),
        insertion_strategy="fixed",
        tree_choice=tree_choice,
        split_choice=split_choice,
    )

    assert tree.root.key == 2
    assert [c and c.key for c in tree.root.children] == [1, None, 3]
    assert tree.root.routing_keys == [1.5, 2.5]
    assert tree.cumulative_search_costs == [2, 3, 5, 7]
    assert_ternary_invariants(tree, (1, 2, 3))


def test_fixed_tree_sorts_the_keys_before_building():
    tree_choice, split_choice = three_key_choices()
    tree = TernaryTree(
        (3, 1, 2), insertion_strategy="fixed",
        tree_choice=tree_choice, split_choice=split_choice,
    )

    assert tree.root.key == 2


def test_single_node_has_leaf_routing_keys_around_its_key():
    tree = TernaryTree((7,), insertion_strategy="random", seed=0)

    assert tree.root.is_leaf
    assert tree.root.routing_keys == [6.5, 7.5]


def test_random_tree_is_reproducible_for_a_seed():
    keys = range(1, 41)
    first = TernaryTree(keys, insertion_strategy="random", seed=9)
    second = TernaryTree(keys, insertion_strategy="random", seed=9)

    assert tree_shape(first.root) == tree_shape(second.root)
    assert first.root.routing_keys == second.root.routing_keys


def test_random_tree_depends_on_the_seed():
    shapes = {
        str(tree_shape(
            TernaryTree(range(1, 41), insertion_strategy="random", seed=s).root
        ))
        for s in range(5)
    }

    assert len(shapes) > 1


@pytest.mark.parametrize("num_keys", [1, 2, 3, 4, 7, 20, 100])
def test_random_tree_is_a_valid_ternary_search_tree(num_keys):
    for seed in range(10):
        tree = TernaryTree(
            range(1, num_keys + 1), insertion_strategy="random", seed=seed
        )

        assert_ternary_invariants(tree, range(1, num_keys + 1))
        assert all(isinstance(node.key, int) for node in ternary_nodes(tree.root))
        assert all(node.num_children <= 3 for node in ternary_nodes(tree.root))


def test_random_tree_routes_every_key_to_its_node():
    tree = TernaryTree(range(1, 61), insertion_strategy="random", seed=4)
    depths = ternary_depths(tree.root)

    for key in range(1, 61):
        before = tree.total_search_cost
        node = tree._search(key)

        assert node.key == key
        assert tree.total_search_cost - before == depths[key]


def test_routing_keys_are_floats_between_neighbouring_keys():
    tree = TernaryTree(range(1, 31), insertion_strategy="random", seed=2)

    for node in ternary_nodes(tree.root):
        assert all(isinstance(key, float) for key in node.routing_keys)
        assert all(key == int(key) + 0.5 for key in node.routing_keys)


def test_unsorted_and_non_list_keys_are_accepted():
    tree = TernaryTree({5, 3, 1, 4, 2}, insertion_strategy="random", seed=0)

    assert_ternary_invariants(tree, range(1, 6))


def test_constructor_does_not_modify_the_input_list():
    keys = [3, 1, 2]
    TernaryTree(keys, insertion_strategy="random", seed=0)

    assert keys == [3, 1, 2]


def test_no_public_insert_or_search():
    tree = TernaryTree((1,), insertion_strategy="random")

    assert not hasattr(tree, "insert")
    assert not hasattr(tree, "search")


def test_search_does_not_change_the_tree():
    tree = TernaryTree(range(1, 21), insertion_strategy="random", seed=1)
    before = tree_shape(tree.root)

    tree._search(7)

    assert tree_shape(tree.root) == before


def test_access_sequence_costs_equal_depth_sums():
    rng = random.Random(0)
    keys = list(range(1, 51))
    accesses = [rng.choice(keys) for _ in range(300)]

    for seed in range(5):
        tree = TernaryTree(
            keys, insertion_strategy="random", access_seq=accesses, seed=seed
        )

        assert_costs_consistent(tree, accesses)
        assert tree.total_search_cost == static_cost(
            ternary_depths(tree.root), accesses
        )


def test_partition_keys_returns_consecutive_nonempty_groups():
    tree = TernaryTree(insertion_strategy="random", seed=0)
    keys = list(range(10))

    assert tree._partition_keys(keys, 1) == [keys]
    for count in (2, 3):
        groups = tree._partition_keys(keys, count)

        assert len(groups) == count
        assert all(groups)
        assert [key for group in groups for key in group] == keys


def test_subtree_min_and_max():
    root = TernaryNode(5)
    root.set_child(0, TernaryNode(2))
    root.children[0].set_child(0, TernaryNode(1))
    root.set_child(2, TernaryNode(9))

    assert TernaryTree._subtree_min(root) == 1
    assert TernaryTree._subtree_max(root) == 9
    assert TernaryTree._subtree_min(root.children[2]) == 9


def test_assign_routing_keys_between_the_children_and_the_node():
    node = TernaryNode(5)
    node.set_child(0, TernaryNode(1))
    node.set_child(2, TernaryNode(9))

    TernaryTree._assign_routing_keys(node)

    assert node.routing_keys == [3.0, 7.0]


def test_assign_routing_keys_with_only_a_left_child():
    node = TernaryNode(5)
    node.set_child(0, TernaryNode(1))

    TernaryTree._assign_routing_keys(node)

    assert node.routing_keys == [3.0, 5.5]


def test_assign_routing_keys_with_only_a_right_child():
    node = TernaryNode(5)
    node.set_child(2, TernaryNode(9))

    TernaryTree._assign_routing_keys(node)

    assert node.routing_keys == [4.5, 7.0]


def test_assign_routing_keys_of_a_leaf_surrounds_its_key():
    node = TernaryNode(5)

    TernaryTree._assign_routing_keys(node)

    assert node.routing_keys == [4.5, 5.5]
