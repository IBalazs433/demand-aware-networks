import random
from collections import Counter

import pytest

from src.data_structures.ternary_splay_tree import TernarySplayTree
from src.data_structures.ternary_tree import TernaryTree
from src.nodes.ternary_node import TernaryNode
from test.helpers import (
    assert_costs_consistent,
    assert_ternary_invariants,
    ternary_depths,
    ternary_nodes,
)


def assert_tree_links(tree):
    seen = set()

    def visit(node, parent=None):
        if node is None:
            return
        assert id(node) not in seen
        seen.add(id(node))
        assert node.parent is parent
        assert len(node.children) == 3
        for child in node.children:
            visit(child, node)

    visit(tree.root)


def tree_with_root(root):
    tree = TernarySplayTree()
    tree.root = root
    return tree


def test_search_uses_three_semi_splay_and_preserves_duplicate_routes():
    parent = TernaryNode(50, routing_keys=(20, 80))
    node = TernaryNode(40, routing_keys=(30, 80))
    leaves = [TernaryNode(key) for key in (10, 25, 45, 90)]
    parent.set_child(1, node)
    parent.set_child(0, leaves[0])
    parent.set_child(2, leaves[3])
    for index, leaf in enumerate(leaves[1:3]):
        node.set_child(index, leaf)
    tree = tree_with_root(parent)
    routing_keys_before = Counter(
        parent.routing_keys + node.routing_keys
    )

    assert tree._search(40) is node

    assert tree.root is node
    assert node.key == 40
    assert parent.key == 50
    assert node.routing_keys == [20, 80]
    assert parent.routing_keys == [30, 80]
    assert Counter(node.routing_keys + parent.routing_keys) == routing_keys_before
    assert node.children[1] is parent
    assert node.children[0] is leaves[0]
    assert node.children[2] is leaves[3]
    assert parent.children == [leaves[1], leaves[2], None]
    assert parent.parent is node
    assert tree.total_rotations == 1
    for identifier in (10, 25, 45, 90):
        assert TernaryTree._search(tree, identifier) is not None
    assert tree._search(50) is parent
    assert_tree_links(tree)


def test_ternary_node_preserves_duplicate_routing_keys():
    node = TernaryNode(5, routing_keys=(4, 4))

    assert node.routing_keys == [4.0, 4.0]
    assert node.child_index_for(4) == 2


def test_search_uses_distant_three_splay_case():
    grandparent = TernaryNode(120, routing_keys=(10, 201))
    parent = TernaryNode(17, routing_keys=(15, 30))
    node = TernaryNode(25, routing_keys=(20, 27))
    leaves = [TernaryNode(key) for key in (5, 12, 16, 24, 28, 35, 220)]
    grandparent.set_child(1, parent)
    parent.set_child(1, node)
    grandparent.set_child(0, leaves[0])
    grandparent.set_child(2, leaves[6])
    parent.set_child(0, leaves[1])
    parent.set_child(2, leaves[5])
    for index, leaf in enumerate(leaves[2:5]):
        node.set_child(index, leaf)
    tree = tree_with_root(grandparent)

    assert tree._search(25) is node

    assert tree.root is node
    assert node.routing_keys == [10, 27]
    assert grandparent.routing_keys == [30, 201]
    assert parent.routing_keys == [15, 20]
    assert node.children[1] is parent
    assert node.children[2] is grandparent
    assert tree.total_rotations == 2
    for identifier in (5, 12, 16, 24, 28, 35, 220):
        assert TernaryTree._search(tree, identifier) is not None
    assert tree._search(17) is parent
    assert tree._search(120) is grandparent
    assert_tree_links(tree)


def test_search_uses_close_three_splay_case():
    grandparent = TernaryNode(22, routing_keys=(10, 201))
    parent = TernaryNode(17, routing_keys=(15, 30))
    node = TernaryNode(25, routing_keys=(20, 30))
    leaves = [TernaryNode(key) for key in (5, 12, 16, 24, 35, 220)]
    grandparent.set_child(1, parent)
    parent.set_child(1, node)
    grandparent.set_child(0, leaves[0])
    grandparent.set_child(2, leaves[5])
    parent.set_child(0, leaves[1])
    parent.set_child(2, leaves[4])
    for index, leaf in enumerate(leaves[2:4]):
        node.set_child(index, leaf)
    tree = tree_with_root(grandparent)
    routing_keys_before = Counter(
        grandparent.routing_keys + parent.routing_keys + node.routing_keys
    )

    assert tree._search(25) is node

    assert tree.root is node
    assert Counter(
        node.routing_keys + parent.routing_keys + grandparent.routing_keys
    ) == routing_keys_before
    assert node.children[0] is parent
    assert parent.children[1] is grandparent
    assert tree.total_rotations == 2
    for identifier in (5, 12, 16, 24, 35, 220):
        assert TernaryTree._search(tree, identifier) is not None
    assert tree._search(22) is grandparent
    assert tree._search(17) is parent
    assert_tree_links(tree)


def test_splay_replaces_a_non_root_subtree_and_continues_to_the_root():
    external_parent = TernaryNode(300, routing_keys=(0, 250))
    grandparent = TernaryNode(120, routing_keys=(10, 201))
    parent = TernaryNode(17, routing_keys=(15, 30))
    node = TernaryNode(25, routing_keys=(20, 27))
    external_parent.set_child(1, grandparent)
    grandparent.set_child(1, parent)
    parent.set_child(1, node)
    tree = tree_with_root(external_parent)

    assert tree._search(25) is node

    assert tree.root is node
    assert node.parent is None
    assert external_parent.parent is node
    assert tree.total_rotations == 3
    assert_tree_links(tree)


def test_access_sequence_splays_during_construction_without_public_search():
    tree = TernarySplayTree(
        node_keys=(1, 2, 3),
        insertion_strategy="random",
        seed=4,
        access_seq=(1,),
    )

    assert tree.root.key == 1
    assert tree.total_search_cost > 0
    assert len(tree.cumulative_search_costs) == 1
    assert not hasattr(tree, "search")


def test_is_a_ternary_tree_and_builds_like_one_without_accesses():
    splay = TernarySplayTree(range(1, 21), seed=3)
    plain = TernaryTree(range(1, 21), insertion_strategy="random", seed=3)

    assert isinstance(splay, TernaryTree)
    assert splay.total_rotations == 0
    assert splay.total_search_cost == 0
    assert [n.key for n in ternary_nodes(splay.root)] == [
        n.key for n in ternary_nodes(plain.root)
    ]


def test_no_public_insert_or_search():
    tree = TernarySplayTree((1, 2, 3), seed=0)

    assert not hasattr(tree, "insert")
    assert not hasattr(tree, "search")


def test_accessing_the_root_does_not_rotate():
    tree = TernarySplayTree(range(1, 11), seed=1)
    root_key = tree.root.key
    tree = TernarySplayTree(range(1, 11), access_seq=(root_key,), seed=1)

    assert tree.root.key == root_key
    assert tree.total_rotations == 0
    assert tree.total_search_cost == 1


def test_accessed_key_becomes_the_root():
    rng = random.Random(0)

    for seed in range(20):
        key = rng.randint(1, 40)
        tree = TernarySplayTree(range(1, 41), access_seq=(key,), seed=seed)

        assert tree.root.key == key
        assert tree.root.parent is None
        assert_ternary_invariants(tree, range(1, 41))


def test_each_access_costs_its_depth_in_the_current_tree():
    rng = random.Random(1)
    keys = list(range(1, 31))
    accesses = [rng.choice(keys) for _ in range(30)]
    full = TernarySplayTree(keys, access_seq=accesses, seed=5)

    for index, key in enumerate(accesses):
        before = TernarySplayTree(keys, access_seq=accesses[:index], seed=5)
        previous = full.cumulative_search_costs[index - 1] if index else 0

        assert (
            full.cumulative_search_costs[index] - previous
            == ternary_depths(before.root)[key]
        )


@pytest.mark.parametrize("num_keys", [3, 4, 7, 20, 100])
def test_random_workloads_keep_the_tree_valid(num_keys):
    rng = random.Random(num_keys)
    keys = list(range(1, num_keys + 1))

    for seed in range(15):
        accesses = [rng.choice(keys) for _ in range(300)]
        tree = TernarySplayTree(keys, access_seq=accesses, seed=seed)

        assert_ternary_invariants(tree, keys)
        assert_costs_consistent(tree, accesses)


def test_every_key_stays_reachable_after_many_splays():
    rng = random.Random(7)
    keys = list(range(1, 61))
    tree = TernarySplayTree(
        keys, access_seq=[rng.choice(keys) for _ in range(500)], seed=7
    )
    depths = ternary_depths(tree.root)

    for key in keys:
        before = tree.total_search_cost
        found = TernaryTree._search(tree, key)

        assert found.key == key
        assert tree.total_search_cost - before == depths[key]


def test_routing_keys_are_a_multiset_preserved_by_each_splay():
    rng = random.Random(8)
    keys = list(range(1, 41))

    for seed in range(10):
        tree = TernarySplayTree(keys, seed=seed)
        for _ in range(60):
            before = Counter(
                k for n in ternary_nodes(tree.root) for k in n.routing_keys
            )
            tree._search(rng.choice(keys))
            after = Counter(
                k for n in ternary_nodes(tree.root) for k in n.routing_keys
            )

            assert before == after


def test_each_node_keeps_two_routing_keys_and_three_child_slots():
    keys = list(range(1, 31))
    tree = TernarySplayTree(keys, access_seq=keys * 3, seed=3)

    for node in ternary_nodes(tree.root):
        assert len(node.routing_keys) == 2
        assert len(node.children) == 3


def test_repeated_access_is_cheap_after_the_first_one():
    tree = TernarySplayTree(range(1, 41), access_seq=(5, 5, 5), seed=1)
    costs = tree.cumulative_search_costs

    assert costs[1] - costs[0] == 1
    assert costs[2] - costs[1] == 1
    assert tree.cumulative_rotations == [tree.total_rotations] * 3


def test_random_construction_is_reproducible_for_a_seed():
    accesses = [3, 9, 1, 27, 3]
    first = TernarySplayTree(range(1, 30), access_seq=accesses, seed=11)
    second = TernarySplayTree(range(1, 30), access_seq=accesses, seed=11)

    assert first.cumulative_search_costs == second.cumulative_search_costs
    assert first.total_rotations == second.total_rotations


def test_sequential_access_rotation_costs_stay_cheap_overall():
    n = 81
    tree = TernarySplayTree(range(1, n + 1), access_seq=range(1, n + 1), seed=0)

    assert tree.total_rotations <= 4 * n


def test_window_start_picks_the_two_elements_covering_a_key():
    keys = [1.5, 2.5, 3.5, 4.5, 5.5, 6.5]

    assert TernarySplayTree._window_start(keys, 0) == 0
    assert TernarySplayTree._window_start(keys, 3) == 1
    assert TernarySplayTree._window_start(keys, 6) == 4
    assert TernarySplayTree._window_start(keys, 100) == 4


def test_merged_keys_nest_the_child_array_at_its_slot():
    parent = TernaryNode(50, routing_keys=(20, 80))
    child = TernaryNode(40, routing_keys=(30, 35))
    parent.set_child(1, child)

    assert TernarySplayTree._merged_keys(parent, child) == [20, 30, 35, 80]


def test_merged_keys_keep_duplicate_separators_in_position():
    parent = TernaryNode(50, routing_keys=(20, 20))
    child = TernaryNode(10, routing_keys=(5, 20))
    parent.set_child(0, child)

    assert TernarySplayTree._merged_keys(parent, child) == [5, 20, 20, 20]


def test_merged_children_replace_the_child_slot_by_its_subtrees():
    parent = TernaryNode(50, routing_keys=(20, 80))
    child = TernaryNode(40, routing_keys=(30, 35))
    leaves = [TernaryNode(k) for k in (10, 25, 33, 37, 90)]
    parent.set_child(1, child)
    parent.set_child(0, leaves[0])
    parent.set_child(2, leaves[4])
    for index, leaf in enumerate(leaves[1:4]):
        child.set_child(index, leaf)

    assert TernarySplayTree._merged_children(parent, child) == [
        leaves[0], leaves[1], leaves[2], leaves[3], leaves[4]
    ]


def test_three_deep_chain_merges_nested_arrays():
    top = TernaryNode(50, routing_keys=(10, 90))
    middle = TernaryNode(30, routing_keys=(20, 40))
    bottom = TernaryNode(25, routing_keys=(22, 28))
    top.set_child(1, middle)
    middle.set_child(1, bottom)

    assert TernarySplayTree._merged_keys(top, middle, bottom) == [
        10, 20, 22, 28, 40, 90
    ]
