# demand-aware-networks

Python implementations and experiments for my MSc thesis on demand-aware data structures and networks at Eötvös Loránd University (ELTE).

**[Read the MSc thesis (PDF)](thesis.pdf)** · [Experiment notebook](experiments/experiments.ipynb) · [Results and figures](experiments/final/)

A search tree can reduce access costs by moving frequently accessed keys closer to the root. In a tree network, communication can start at any node, so the goal is to bring frequently communicating pairs closer together.

The main contribution of the thesis is **distributed $k$-ary SplayNet**. It extends the cluster formation procedure of distributed binary SplayNet to support concurrent $k$-ary restructuring operations. The experiments examine how the maximum number of children per node and the locality of requests affect communication cost and completion time.

## Models and repository structure

| Directory | Contents |
| --- | --- |
| [src/data_structures](src/data_structures/) | Binary and $k$-ary search trees, optimal static trees and splay trees |
| [src/networks](src/networks/) | Static tree networks, optimal static networks and centralized SplayNet |
| [src/distributed_networks](src/distributed_networks/) | Binary and $k$-ary SplayNet simulations with a shared round scheduler |
| [src/nodes](src/nodes/) | Node types, routing arrays and distributed node states |
| [src/workloads](src/workloads/) | Seeded generators for single-node accesses and pairwise requests |
| [test](test/) | Unit tests, structural checks and exhaustive tests on small instances |

The optimal static models use dynamic programming to choose a fixed tree for a known request sequence. The self-adjusting models update the tree as requests arrive. For $k$-ary networks, the static optimum is computed in the routing-based model, while SplayNet can redistribute routing keys independently of node identifiers.

The distributed simulator admits one request per synchronous round. A central scheduler selects disjoint clusters so that several requests can make progress in the same round. The simulator counts logical rounds and does not model individual messages or hardware delays.

## Setup

Run the following commands from the repository root with Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

## Example

Simulate 1,000 uniformly sampled requests on a distributed 4-ary SplayNet with 100 nodes.

```python
from src.distributed_networks import DistributedKArySplayTreeNetwork
from src.workloads import UniformWorkload

requests = UniformWorkload(100, 1000, dim=2, seed=42).generate().tolist()
network = DistributedKArySplayTreeNetwork(range(100), requests, k=4, seed=1)

print("Average cost per request:", network.average_communication_cost)
print("Restructuring steps:", network.total_work)
print("Rounds:", network.makespan)
```

Average cost includes service and restructuring, work counts restructuring steps, and makespan counts rounds.

## Reproducing the experiments

```bash
python -m pip install matplotlib jupyterlab
jupyter lab experiments/experiments.ipynb
```

Set `PREVIEW` in the [notebook](experiments/experiments.ipynb), restart the kernel and run all cells. Each run writes CSV results and PDF figures to the selected directory.

| Setting | Repetitions per configuration | Output |
| --- | ---: | --- |
| `PREVIEW = True` | 3 | `experiments/preview/` |
| `PREVIEW = False` | 10 | `experiments/final/` |

| Experiment | Comparison |
| --- | --- |
| E1 | Search costs and rotations in binary search trees |
| E2 | Communication costs and rotations in binary networks |
| E3 | Adaptation to changes in workload order |
| E4 | Optimal static and self-adjusting networks as $k$ varies |
| E5 | $k$-ary SplayNet as the network grows |
| E6 | Effects of request repetition and hot-set probability |
| E7 | Centralized and distributed communication costs and makespan |
| E8 | Distributed makespan and the number of requests progressing per round |

The full network size sweep uses 20, 50, 100, 200 and 500 nodes, with a sequence of $10n$ requests for each size $n$. The arity sweep uses $k \in \{2,4,8,16,32\}$. The notebook sets separate seeds for workload generation and initial tree construction.

## Tests

Run `python -m pytest -q` from the repository root. The tests check tree invariants, cost accounting and distributed scheduling. They also verify static optimality by exhaustive enumeration on small instances.
