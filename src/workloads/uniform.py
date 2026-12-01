"""
Function to generate a uniform workload for data structures and networks.
"""

import numpy as np


def generate_uniform_workload(num_nodes, num_requests, dim=1, seed=None):
    """
    Generates a uniform workload for data structures and networks.

    Parameters
    ----------
    num_nodes : int
        The number of nodes in the network.
    num_requests : int
        The number of requests to generate.
    dim : int, optional
        Number of coordinates in each request (default is 1).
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
        workload[i] = rng.choice(num_nodes, size=dim, replace=False)
    if dim == 1:
        workload = workload[:, 0]

    return workload
