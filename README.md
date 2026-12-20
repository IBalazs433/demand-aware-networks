# demand-aware-networks

A Python implementation and simulation framework for demand-aware tree
structures and network models. The project focuses on comparing how static,
adaptive, optimal, and distributed algorithms respond to a workload of node
accesses or pairwise requests.

The repository is intended for reproducible experiments and applied-mathematics
research. It is not a production network library.

## Goal

The main goal is to measure and compare the cost of locating nodes or serving
requests under different tree topologies and update strategies.

The implemented models distinguish between:

- search cost, measured by the number of visited nodes,
- communication cost, measured by the path or work needed to serve requests,
- structural work, measured by rotations or k-ary rebuild operations,
- distributed makespan, measured in synchronous rounds.

## Implemented data structures

### Binary search tree

`BinarySearchTree` supports fixed insertion order or seeded random insertion.
It provides private search and insertion operations, search-cost counters, and
binary nodes with left, right, and parent links.

### Binary optimal search tree

`BinaryOptimalSearchTree` constructs a fixed binary tree that minimizes search
cost for a complete access sequence. It uses dynamic programming and access
frequencies, then inserts the chosen roots to realize the optimal structure.

### Binary splay tree

`BinarySplayTree` extends the binary search tree with splay operations. Each
access moves the visited or boundary node toward the root using zig, zig-zig,
and zig-zag rotations. Search cost and rotation counters are tracked separately.

### K-ary search tree

`KArySearchTree` maintains up to `k` children per node and routing separators
for deciding which child contains a key. It supports fixed dynamic-programming
construction and seeded random construction.

### K-ary optimal search tree

`KAryOptimalSearchTree` uses dynamic programming to construct a fixed k-ary
forest and tree for a given access sequence. The `k` parameter limits the
maximum number of children and forest roots.

### K-ary splay tree

`KArySplayTree` applies semi-splay and full k-ary splay operations to move a
visited node toward the root. Semi-splays and full splays rebuild routing keys
and child subtrees while preserving the k-ary invariant.

## Networks

Network classes evaluate pairwise requests on the corresponding static or
adaptive tree structures.

- `BinaryTreeNetwork` computes communication distance through a binary search tree.
- `BinaryOptimalTreeNetwork` chooses a fixed optimal binary structure from a request matrix.
- `BinarySplayTreeNetwork` performs SplayNet-style sender and receiver restructuring.
- `KAryTreeNetwork` computes communication distance through a k-ary search tree.
- `OptimalKAryTreeNetwork` constructs an optimal k-ary network from request weights.
- `KArySplayTreeNetwork` applies k-ary splay restructuring to network requests.

Most network requests are represented as `(sender_key, receiver_key)` pairs.
Requests containing absent or equal keys should be treated as free requests;
concrete implementations should still append one cumulative cost entry per
request sequence position where that is part of the cost model.

## Distributed networks

The distributed modules provide centralized simulations of round-based
network behavior. They do not simulate individual network messages or machine
processes.

- `DistributedBinarySplayTreeNetwork` schedules binary splay requests into rounds.
- `DistributedKArySplayTreeNetwork` schedules k-ary splay requests into rounds.

Assumptions:

- Each request arrives in sequence, with request index `i` arriving in round `i + 1`.
- Endpoint pairs persist until communication succeeds.
- Each round prioritizes non-overlapping requests and clusters.
- Node states track passive, climbing, waiting, and communicating behavior.
- Communication has unit cost, while rotations or k-ary rebuilds contribute their own work.
- The mixin computes makespan and cost centrally from the shared topology.

This framework is designed for comparative simulation rather than a proof of
protocol correctness or an implementation of a real distributed system.

## Workload generators

The workload module provides uniform, temporal, and hot-set generators:

- `UniformWorkload`: independently generated distinct nodes per request.
- `TemporalWorkload`: repeats the previous request with configurable probability.
- `HotSetWorkload`: assigns higher selection probability to a randomly chosen hot set.

Each class exposes `generate(seed=None)`, allowing seed overrides after
construction. Existing `generate_*_workload(...)` functions remain available as
compatibility wrappers.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with:

```text
.venv\Scripts\activate
```

## Basic usage

```python
from src.data_structures import BinarySearchTree
from src.workloads import UniformWorkload

workload = UniformWorkload(
    num_nodes=20,
    num_requests=100,
    dim=1,
    seed=42,
)
accesses = workload.generate().tolist()

tree = BinarySearchTree(
    range(20),
    access_seq=accesses,
    insertion_strategy="random",
    seed=1,
)

print(tree.total_search_cost)
```

The package also supports k-ary and optimal constructions through
`src.data_structures`, network models through `src.networks`, and distributed
models through `src.distributed_networks`.

## Running tests

```bash
python -m pytest -q
```

The tests cover node invariants, static and optimal structures, splay behavior,
network communication costs, distributed round scheduling, and workload shapes.

## Experiments

The `experiments/` folder is reserved for thesis experiments, result
generation, plotting, and configuration. A future structure may include:

```text
experiments/
  configs/
  scripts/
  notebooks/
  results/
```

Experiment scripts should accept explicit seed values and write machine-readable
summaries so that tables and plots can be reproduced.

## Repository status

Some legacy or ternary modules may still be absent or outside the current
public package exports. New research code should import currently exported
binary and k-ary classes from `src.data_structures`, `src.networks`, and
`src.distributed_networks`.

## References

Add the main literature for the thesis here. Suggested entries:

- Sleator and Tarjan — self-adjusting binary search trees and splay trees.
- Knuth — optimal binary search trees and dynamic programming.
- Any or all sources used for k-ary search-tree and k-ary splay formulations.
- Avin, Schmid, and the distributed demand-aware network literature used for
  the round-based and cluster-based simulation.
- Any workload-generation, experimental methodology, or reproducibility references.

Example citation format:

> Author(s). *Title*. Venue or publisher, year. DOI or URL.
