"""
Function to generate a hot set workload for data structures and networks.
"""

import numpy as np


def generate_hot_set_workload(
    num_nodes, num_requests, dim, hot_set_frac, hot_set_prob, seed=None
):
    """
    Generate a hot set workload for data structures and networks.

    Parameters
    ----------
    num_nodes : int
        Number of nodes in the network.
    num_requests : int
        Number of requests to generate.
    dim : int
        Number of distinct nodes in each request.
    hot_set_frac : float
        Fraction of nodes belonging to the hot set.
    hot_set_prob : float
        Probability of selecting a node from the hot set.
    seed : int, optional
        Random seed for reproducibility (default is None).

    Returns
    -------
    workload : np.ndarray
        Shape (num_requests,) when dim is 1, otherwise (num_requests, dim).
    """

    rng = np.random.default_rng(seed)

    nodes = np.arange(num_nodes)
    hot_set_size = int(num_nodes * hot_set_frac)
    hot_set = rng.choice(nodes, size=hot_set_size, replace=False)

    workload = np.empty((num_requests, dim), dtype=int)

    for i in range(num_requests):
        request = np.empty(dim, dtype=int)

        for j in range(dim):
            available = np.setdiff1d(nodes, request[:j], assume_unique=True)
            available_hot = np.intersect1d(hot_set, available, assume_unique=True)

            if rng.random() < hot_set_prob and available_hot.size > 0:
                choices = available_hot
            else:
                choices = available
            request[j] = rng.choice(choices)

        workload[i] = request

    return workload[:, 0] if dim == 1 else workload