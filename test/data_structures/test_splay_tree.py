import random

from src.data_structures import BinarySearchTree
from src.data_structures import BinarySplayTree
from test.helpers import (
    assert_bst_invariants,
    assert_costs_consistent,
    bst_depths,
)


def tree_shape(node):
    if node is None:
        return None
    return (node.key, tree_shape(node.left), tree_shape(node.right))


def test_is_a_bst_and_builds_like_one_without_accesses():
    splay = BinarySplayTree((10, 5, 15, 2), insertion_strategy="fixed")
    plain = BinarySearchTree((10, 5, 15, 2))

    assert isinstance(splay, BinarySearchTree)
    assert tree_shape(splay.root) == tree_shape(plain.root)
    assert splay.total_rotations == 0
    assert splay.total_search_cost == 0


def test_constructor_builds_tree_and_sets_parent_links():
    tree = BinarySplayTree((10, 5, 15), insertion_strategy="fixed")

    assert tree.root.key == 10
    assert tree.root.left.parent is tree.root
    assert tree.root.right.parent is tree.root
    assert_bst_invariants(tree, (5, 10, 15))


def test_no_public_insert_or_search_methods():
    tree = BinarySplayTree((10,))

    assert not hasattr(tree, "insert")
    assert not hasattr(tree, "search")


def test_random_insertion_is_reproducible_for_a_seed():
    first = BinarySplayTree(range(1, 21), insertion_strategy="random", seed=3)
    second = BinarySplayTree(range(1, 21), insertion_strategy="random", seed=3)

    assert tree_shape(first.root) == tree_shape(second.root)


def test_accessing_the_root_does_not_rotate():
    tree = BinarySplayTree((10,), access_seq=(10,))

    assert tree.root.key == 10
    assert tree.total_search_cost == 1
    assert tree.total_rotations == 0


def test_zig_right_child_of_root():
    tree = BinarySplayTree((10, 5), access_seq=(5,), insertion_strategy="fixed")

    assert tree_shape(tree.root) == (5, None, (10, None, None))
    assert tree.total_rotations == 1
    assert tree.total_search_cost == 2
    assert_bst_invariants(tree, (5, 10))


def test_zig_left_child_of_root():
    tree = BinarySplayTree((5, 10), access_seq=(10,), insertion_strategy="fixed")

    assert tree_shape(tree.root) == (10, (5, None, None), None)
    assert tree.total_rotations == 1


def test_zig_zig_left_chain():
    tree = BinarySplayTree((10, 5, 2), access_seq=(2,), insertion_strategy="fixed")

    assert tree_shape(tree.root) == (2, None, (5, None, (10, None, None)))
    assert tree.total_search_cost == 3
    assert tree.total_rotations == 2


def test_zig_zig_right_chain():
    tree = BinarySplayTree((2, 5, 10), access_seq=(10,), insertion_strategy="fixed")

    assert tree_shape(tree.root) == (10, (5, (2, None, None), None), None)
    assert tree.total_rotations == 2


def test_zig_zag_left_right():
    tree = BinarySplayTree((10, 2, 5), access_seq=(5,), insertion_strategy="fixed")

    assert tree_shape(tree.root) == (5, (2, None, None), (10, None, None))
    assert tree.total_rotations == 2


def test_zig_zag_right_left():
    tree = BinarySplayTree((2, 10, 5), access_seq=(5,), insertion_strategy="fixed")

    assert tree_shape(tree.root) == (5, (2, None, None), (10, None, None))
    assert tree.total_rotations == 2


def test_cost_and_rotations_accumulate_over_the_access_sequence():
    tree = BinarySplayTree((10, 5, 15), access_seq=(5, 15), insertion_strategy="fixed")

    assert tree.cumulative_search_costs == [2, 5]
    assert tree.total_search_cost == 5
    assert tree.total_rotations == 3
    assert tree.cumulative_rotations == [1, 3]
    assert tree.total_access_cost == 8
    assert tree.cumulative_access_costs == [3, 8]
    assert tree.average_search_cost == 2.5
    assert tree.average_restructuring_cost == 1.5
    assert tree.average_access_cost == 4.0
    assert_bst_invariants(tree, (5, 10, 15))


def test_repeated_access_is_cheap_after_the_first_one():
    tree = BinarySplayTree(range(1, 16), access_seq=(1, 1, 1))

    first = tree.cumulative_search_costs[0]
    assert tree.cumulative_search_costs == [first, first + 1, first + 2]
    assert tree.cumulative_rotations == [tree.total_rotations] * 3


def test_accessed_key_becomes_the_root_each_time():
    rng = random.Random(0)
    keys = list(range(1, 31))

    for _ in range(20):
        key = rng.choice(keys)
        tree = BinarySplayTree(keys, insertion_strategy="random", seed=1)
        tree._search(key)

        assert tree.root.key == key
        assert tree.root.parent is None
        assert_bst_invariants(tree, keys)


def test_each_access_costs_its_depth_in_the_current_tree():
    rng = random.Random(1)
    keys = list(range(1, 26))
    accesses = [rng.choice(keys) for _ in range(40)]
    full = BinarySplayTree(keys, insertion_strategy="random", access_seq=accesses, seed=2)

    for index, key in enumerate(accesses):
        before = BinarySplayTree(
            keys, insertion_strategy="random", access_seq=accesses[:index], seed=2
        )
        expected = bst_depths(before.root)[key]
        previous = full.cumulative_search_costs[index - 1] if index else 0

        assert full.cumulative_search_costs[index] - previous == expected


def test_access_sequence_preserves_bst_invariants():
    rng = random.Random(3)
    keys = list(range(1, 61))
    accesses = [rng.choice(keys) for _ in range(300)]
    tree = BinarySplayTree(keys, insertion_strategy="random", access_seq=accesses, seed=4)

    assert_bst_invariants(tree, keys)
    assert_costs_consistent(tree, accesses)


def test_sequential_access_rotation_costs_stay_linear_overall():
    n = 64
    tree = BinarySplayTree(range(1, n + 1), access_seq=list(range(1, n + 1)))

    assert tree.total_rotations <= 3 * n


def test_rotation_counter_counts_single_rotations():
    tree = BinarySplayTree((10, 5, 2, 1), access_seq=(1,), insertion_strategy="fixed")

    assert tree.total_rotations == 3
