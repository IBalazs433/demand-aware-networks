"""
Function to generate a temporal workload for data structures and networks.
"""

import numpy as np


def generate_temporal_workload(num_nodes, num_requests, dim, repeat_prob, seed=None):
    """
    Generates a temporal workload for data structures and networks.

    Parameters
    ----------
    num_nodes : int
        The number of nodes in the network.
    num_requests : int
        The number of requests to generate.
    dim : int
        Number of coordinates in each request.
    repeat_prob : float
        The probability of repeating the previous request.
    seed : int, optional
        Random seed for reproducibility (default is None).

    Returns
    -------
    workload : np.ndarray
        Shape (num_requests,) when dim is 1, otherwise (num_requests, dim).
    """

    rng = np.random.default_rng(seed)

    workload = np.empty((num_requests, dim), dtype=int)
    for i in range(num_requests):
        if i > 0 and rng.random() < repeat_prob:
            workload[i] = workload[i - 1]
        else:
            workload[i] = rng.choice(num_nodes, size=dim, replace=False)
    if dim == 1:
        workload = workload[:, 0]

    return workload
