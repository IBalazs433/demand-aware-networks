from src.data_structures.bst import BinarySearchTree
from test.helpers import (
    assert_bst_invariants,
    assert_costs_consistent,
    bst_depths,
    static_cost,
)


def tree_shape(node):
    if node is None:
        return None
    return (node.key, tree_shape(node.left), tree_shape(node.right))


def test_constructor_builds_tree_and_sets_parent_links():
    tree = BinarySearchTree((10, 5, 15))

    assert tree.root.key == 10
    assert tree.root.left.key == 5
    assert tree.root.right.key == 15
    assert tree.root.parent is None
    assert tree.root.left.parent is tree.root
    assert tree.root.right.parent is tree.root
    assert_bst_invariants(tree, (5, 10, 15))


def test_fixed_insertion_follows_the_given_order():
    tree = BinarySearchTree((1, 2, 3))

    assert tree_shape(tree.root) == (1, None, (2, None, (3, None, None)))


def test_accepts_any_iterable_of_keys():
    tree = BinarySearchTree(iter((2, 1, 3)), access_seq=iter((1, 3)))

    assert tree.root.key == 2
    assert tree.cumulative_search_costs == [2, 4]


def test_random_insertion_is_reproducible_for_a_seed():
    keys = range(1, 21)
    first = BinarySearchTree(keys, insertion_strategy="random", seed=5)
    second = BinarySearchTree(keys, insertion_strategy="random", seed=5)

    assert tree_shape(first.root) == tree_shape(second.root)


def test_random_insertion_depends_on_the_seed():
    keys = range(1, 31)
    shapes = {
        str(tree_shape(
            BinarySearchTree(keys, insertion_strategy="random", seed=seed).root
        ))
        for seed in range(5)
    }

    assert len(shapes) > 1


def test_random_insertion_keeps_all_keys_and_invariants():
    tree = BinarySearchTree(range(1, 51), insertion_strategy="random", seed=1)

    assert_bst_invariants(tree, range(1, 51))


def test_constructor_does_not_modify_the_input_list():
    keys = [3, 1, 2]
    BinarySearchTree(keys, insertion_strategy="random", seed=1)

    assert keys == [3, 1, 2]


def test_tree_has_no_public_insert_or_search():
    tree = BinarySearchTree((1,))

    assert not hasattr(tree, "insert")
    assert not hasattr(tree, "search")


def test_search_returns_node_and_counts_visited_nodes():
    tree = BinarySearchTree((10, 5, 15, 2))

    node = tree._search(2)

    assert node.key == 2
    assert tree.total_search_cost == 3
    assert tree.cumulative_search_costs == [3]


def test_search_does_not_change_the_tree():
    tree = BinarySearchTree((10, 5, 15, 2))
    before = tree_shape(tree.root)

    tree._search(2)

    assert tree_shape(tree.root) == before


def test_access_sequence_is_evaluated_during_construction():
    tree = BinarySearchTree((10, 5, 15), access_seq=(10, 5, 15, 5))

    assert tree.cumulative_search_costs == [1, 3, 5, 7]
    assert tree.total_search_cost == 7


def test_cumulative_costs_match_depth_sums_on_random_trees():
    keys = list(range(1, 41))
    access_seq = [((i * 7) % 40) + 1 for i in range(200)]

    for seed in range(5):
        tree = BinarySearchTree(
            keys, insertion_strategy="random", access_seq=access_seq, seed=seed
        )
        depths = bst_depths(tree.root)

        assert_costs_consistent(tree, access_seq)
        assert tree.total_search_cost == static_cost(depths, access_seq)


def test_cumulative_costs_are_prefix_sums_of_depths():
    tree = BinarySearchTree((4, 2, 6, 1), access_seq=(1, 6, 4))

    assert tree.cumulative_search_costs == [3, 5, 6]
