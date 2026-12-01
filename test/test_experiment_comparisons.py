"""Verify experiment inputs, metric calculations, and generated artifacts."""

import json
from pathlib import Path

import numpy as np
import pytest

comparisons = pytest.importorskip(
    "experiments.comparisons", reason="The experiments package is not present"
)
ARITIES = comparisons.ARITIES
WORKLOADS = comparisons.WORKLOADS
generate_workload = comparisons.generate_workload
moving_average = comparisons.moving_average
run_comparisons = comparisons.run_comparisons
from src.data_structures.kary_tree import KaryTree
from src.distributed_networks.distributed_kary_splay_network import DistributedKarySplayNetwork
from src.distributed_networks.distributed_splay_network import DistributedSplayNetwork
from src.distributed_networks.distributed_ternary_splay_network import DistributedTernarySplayNetwork
from src.networks.kary_network import KaryTreeNetwork


@pytest.mark.parametrize("name", WORKLOADS)
def test_workloads_are_reproducible_valid_and_share_requests(name):
    accesses = generate_workload(name, 8, 30, 1)
    pairs = generate_workload(name, 8, 30, 2)
    assert accesses == generate_workload(name, 8, 30, 1)
    assert len(accesses) == len(pairs) == 30
    assert all(1 <= key <= 8 for key in accesses)
    assert all(1 <= a <= 8 and 1 <= b <= 8 and a != b for a, b in pairs)


def test_moving_average():
    np.testing.assert_allclose(moving_average([1, 2, 6, 8], 3), [1, 1.5, 3, 16 / 3])
    assert len(moving_average([], 3)) == 0
    with pytest.raises(ValueError, match="positive"):
        moving_average([1], 0)


def test_notebook_distributed_workloads_use_shared_round_schedule():
    notebook_path = Path(__file__).resolve().parents[1] / "experiments" / "experiments.ipynb"
    notebook = json.loads(notebook_path.read_text())
    cells = {cell.get("id"): "".join(cell["source"]) for cell in notebook["cells"]}
    namespace = {}
    exec(cells["d7a23f90"], namespace)  # pylint: disable=exec-used
    exec(cells["run-and-plot"].replace("%matplotlib inline\n", ""), namespace)  # pylint: disable=exec-used
    namespace.update(
        uniform_workload=None, hot_set_workload=None, temporal_workload=None,
    )
    exec(cells["comparison-workloads"], namespace)  # pylint: disable=exec-used
    factory_code = cells["distributed-code"].split("\nfor name, workload", 1)[0]
    exec(factory_code, namespace)  # pylint: disable=exec-used
    for generator in namespace["request_workloads"].values():
        results = namespace["run_experiments"](
            namespace["distributed_networks"], generator, 10, 8, 1,
            metrics=namespace["distributed_metrics"],
        )
        for values in results["active_requests_per_round"].values():
            assert values[0, 0] == 1
        for values in results["cumulative_communication_costs"].values():
            assert values.shape == (1, 8)


@pytest.mark.parametrize("section", ["distributed", "all"])
def test_activity_plots_include_four_correct_rolling_series(tmp_path, monkeypatch, section):
    plotted = {}

    def capture(series, ylabel, title, path, xlabel="Request number", note=None):
        if path.name.startswith("displaynet_"):
            plotted[path.name] = {label: np.asarray(values) for label, values in series}

    monkeypatch.setattr(comparisons, "plot_lines", capture)
    if section == "all":
        monkeypatch.setattr(comparisons, "plot_arity", lambda *args, **kwargs: None)
    summary = run_comparisons(tmp_path, num_nodes=5, num_requests=8, window=3,
                              sections=(section,))
    for name in WORKLOADS:
        pairs = generate_workload(name, 5, 8, 2)
        requests = [tuple(pair) for pair in pairs]
        keys = range(1, 6)
        networks = {
            "DiSplayNet": DistributedSplayNetwork(
                keys, requests, insertion_strategy="random", seed=1),
            "Ternary DiSplayNet": DistributedTernarySplayNetwork(
                keys, requests, seed=1),
            "K-ary DiSplayNet (k=5)": DistributedKarySplayNetwork(
                keys, requests, k=5, seed=1),
            "K-ary DiSplayNet (k=10)": DistributedKarySplayNetwork(
                keys, requests, k=10, seed=1),
        }
        for prefix, attribute in (
            ("running_requests", "active_requests_per_round"),
            ("progressed_requests", "progressed_requests_per_round"),
        ):
            series = plotted[f"displaynet_{prefix}_{name}.png"]
            assert len(series) == 4
            for label, network in networks.items():
                values = series[f"{label} ({network.rounds} rounds)"]
                np.testing.assert_allclose(values, moving_average(getattr(network, attribute), 3))
        for label, network in networks.items():
            assert summary["workloads"][name]["distributed"][label] == {
                "work": network.total_communication_cost, "rounds": network.rounds,
            }
        if section == "all":
            k5 = summary["workloads"][name]["kary_distributed"][ARITIES.index(5)]
            assert k5["work"] == networks["K-ary DiSplayNet (k=5)"].total_communication_cost
            assert k5["rounds"] == networks["K-ary DiSplayNet (k=5)"].rounds


def test_full_experiment_generates_reproducible_metrics_and_all_images(tmp_path):
    output = tmp_path / "plots"
    summary = run_comparisons(output, num_nodes=5, num_requests=8, window=3)
    assert json.loads((output / "comparison_summary.json").read_text()) == summary
    assert summary["parameters"]["arities"] == list(ARITIES)
    expected = {"cumulative_access_cost.png"}
    for name in WORKLOADS:
        expected.update(f"{prefix}_{name}.png" for prefix in (
            "cumulative_access_cost", "splay_cumulative_access_cost",
            "comparison_structures", "comparison_networks",
            "displaynet_running_requests", "displaynet_progressed_requests",
            "kary_access", "kary_network", "kary_distributed_work",
            "kary_distributed_rounds",
        ))
        result = summary["workloads"][name]
        accesses = generate_workload(name, 5, 8, 1)
        requests = [tuple(pair) for pair in generate_workload(name, 5, 8, 2)]
        for index, k in enumerate(ARITIES):
            tree = KaryTree(range(1, 6), accesses, k=k, seed=1)
            network = KaryTreeNetwork(range(1, 6), requests, k=k, seed=1)
            assert result["kary_access"]["Random static"][index] == tree.total_search_cost
            assert result["kary_network"]["Random static"][index] == network.total_communication_cost
            assert result["kary_access"]["Optimal static"][index] <= tree.total_search_cost
            assert result["kary_network"]["Optimal static"][index] <= network.total_communication_cost
    assert {path.name for path in output.glob("*.png")} == expected
    for name in expected:
        assert (output / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize(
    "kwargs", [{"num_nodes": 2}, {"num_requests": 0}, {"window": 0}]
)
def test_invalid_experiment_parameters_are_rejected(tmp_path, kwargs):
    with pytest.raises(ValueError):
        run_comparisons(tmp_path, **kwargs)
