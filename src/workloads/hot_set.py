"""
Class and function for generating hot-set workloads.
"""

from __future__ import annotations

import numpy as np


class HotSetWorkload:
    """
    Hot-set workload generator.

    Parameters
    ----------
    num_nodes : int
        The number of nodes in the network.
    num_requests : int
        The number of requests to generate.
    dim : int, default=1
        The number of distinct nodes in each request.
    hot_set_frac : float, default=0.1
        Fraction of nodes belonging to the hot set.
    hot_set_prob : float, default=0.8
        Probability of selecting a node from the hot set.
    seed : int | None, default=None
        The default random seed.

    Methods
    -------
    generate(seed)
        Generate the workload, optionally overriding the default seed.
    """

    def __init__(
        self,
        num_nodes: int,
        num_requests: int,
        dim: int = 1,
        hot_set_frac: float = 0.1,
        hot_set_prob: float = 0.8,
        seed: int | None = None,
    ) -> None:
        """
        Initialize a hot-set workload generator.
        """
        if num_nodes < 1:
            raise ValueError("num_nodes must be at least 1")
        if num_requests < 0:
            raise ValueError("num_requests must be non-negative")
        if dim < 1:
            raise ValueError("dim must be at least 1")
        if dim > num_nodes:
            raise ValueError("dim cannot exceed num_nodes")
        if not 0 <= hot_set_frac <= 1:
            raise ValueError("hot_set_frac must be between 0 and 1")
        if not 0 <= hot_set_prob <= 1:
            raise ValueError("hot_set_prob must be between 0 and 1")

        self.num_nodes = num_nodes
        self.num_requests = num_requests
        self.dim = dim
        self.hot_set_frac = hot_set_frac
        self.hot_set_prob = hot_set_prob
        self.seed = seed

    def generate(self, seed: int | None = None) -> np.ndarray:
        """
        Generate the hot-set workload.

        Parameters
        ----------
        seed : int | None, default=None
            Override the default seed for this generation.

        Returns
        -------
        np.ndarray
            Shape (num_requests,) when dim is 1, otherwise (num_requests, dim).
        """
        rng = np.random.default_rng(seed if seed is not None else self.seed)

        nodes = np.arange(self.num_nodes)
        hot_set_size = int(self.num_nodes * self.hot_set_frac)
        hot_set = rng.choice(nodes, size=hot_set_size, replace=False)

        workload = np.empty((self.num_requests, self.dim), dtype=int)
        for request_index in range(self.num_requests):
            request = np.empty(self.dim, dtype=int)

            for coordinate in range(self.dim):
                available = np.setdiff1d(
                    nodes,
                    request[:coordinate],
                    assume_unique=True,
                )
                available_hot = np.intersect1d(
                    hot_set,
                    available,
                    assume_unique=True,
                )

                if rng.random() < self.hot_set_prob and available_hot.size > 0:
                    choices = available_hot
                else:
                    choices = available
                request[coordinate] = rng.choice(choices)

            workload[request_index] = request

        return workload[:, 0] if self.dim == 1 else workload


def generate_hot_set_workload(
    num_nodes: int,
    num_requests: int,
    dim: int = 1,
    hot_set_frac: float = 0.1,
    hot_set_prob: float = 0.8,
    seed: int | None = None,
) -> np.ndarray:
    """
    Generate a hot-set workload.

    Parameters
    ----------
    num_nodes : int
        The number of nodes in the network.
    num_requests : int
        The number of requests to generate.
    dim : int, default=1
        The number of distinct nodes in each request.
    hot_set_frac : float, default=0.1
        Fraction of nodes belonging to the hot set.
    hot_set_prob : float, default=0.8
        Probability of selecting a node from the hot set.
    seed : int | None, default=None
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Shape (num_requests,) when dim is 1, otherwise (num_requests, dim).
    """
    return HotSetWorkload(
        num_nodes,
        num_requests,
        dim,
        hot_set_frac,
        hot_set_prob,
        seed,
    ).generate()
