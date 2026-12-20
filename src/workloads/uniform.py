"""
Class and function for generating uniform workloads.
"""

from __future__ import annotations

import numpy as np


class UniformWorkload:
    """
    Uniform workload generator.

    Parameters
    ----------
    num_nodes : int
        The number of nodes in the network.
    num_requests : int
        The number of requests to generate.
    dim : int, default=1
        The number of distinct nodes in each request.
    seed : int | None, default=None
        The default random seed.

    Attributes
    ----------
    num_nodes : int
        The number of nodes in the network.
    num_requests : int
        The number of requests to generate.
    dim : int
        The number of nodes in each request.
    seed : int | None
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
        seed: int | None = None,
    ) -> None:
        """
        Initialize a uniform workload generator.
        """
        if num_nodes < 1:
            raise ValueError("num_nodes must be at least 1")
        if num_requests < 0:
            raise ValueError("num_requests must be non-negative")
        if dim < 1:
            raise ValueError("dim must be at least 1")
        if dim > num_nodes:
            raise ValueError("dim cannot exceed num_nodes")

        self.num_nodes = num_nodes
        self.num_requests = num_requests
        self.dim = dim
        self.seed = seed

    def generate(self, seed: int | None = None) -> np.ndarray:
        """
        Generate the workload.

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

        workload = np.empty((self.num_requests, self.dim), dtype=int)
        for index in range(self.num_requests):
            workload[index] = rng.choice(
                self.num_nodes,
                size=self.dim,
                replace=False,
            )

        return workload[:, 0] if self.dim == 1 else workload


def generate_uniform_workload(
    num_nodes: int,
    num_requests: int,
    dim: int = 1,
    seed: int | None = None,
) -> np.ndarray:
    """
    Generate a uniform workload.

    Parameters
    ----------
    num_nodes : int
        The number of nodes in the network.
    num_requests : int
        The number of requests to generate.
    dim : int, default=1
        The number of distinct nodes in each request.
    seed : int | None, default=None
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Shape (num_requests,) when dim is 1, otherwise (num_requests, dim).
    """
    return UniformWorkload(num_nodes, num_requests, dim, seed).generate()
