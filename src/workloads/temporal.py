"""
Class and function for generating temporal workloads.
"""

from __future__ import annotations

import numpy as np


class TemporalWorkload:
    """
    Temporal workload generator.

    Parameters
    ----------
    num_nodes : int
        The number of nodes in the network.
    num_requests : int
        The number of requests to generate.
    dim : int, default=1
        The number of distinct nodes in each request.
    repeat_prob : float, default=0.5
        The probability of repeating the previous request.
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
        repeat_prob: float = 0.5,
        seed: int | None = None,
    ) -> None:
        """
        Initialize a temporal workload generator.
        """
        if num_nodes < 1:
            raise ValueError("num_nodes must be at least 1")
        if num_requests < 0:
            raise ValueError("num_requests must be non-negative")
        if dim < 1:
            raise ValueError("dim must be at least 1")
        if dim > num_nodes:
            raise ValueError("dim cannot exceed num_nodes")
        if not 0 <= repeat_prob <= 1:
            raise ValueError("repeat_prob must be between 0 and 1")

        self.num_nodes = num_nodes
        self.num_requests = num_requests
        self.dim = dim
        self.repeat_prob = repeat_prob
        self.seed = seed

    def generate(self, seed: int | None = None) -> np.ndarray:
        """
        Generate the temporal workload.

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
            if index > 0 and rng.random() < self.repeat_prob:
                workload[index] = workload[index - 1]
            else:
                workload[index] = rng.choice(
                    self.num_nodes,
                    size=self.dim,
                    replace=False,
                )

        return workload[:, 0] if self.dim == 1 else workload


def generate_temporal_workload(
    num_nodes: int,
    num_requests: int,
    dim: int = 1,
    repeat_prob: float = 0.5,
    seed: int | None = None,
) -> np.ndarray:
    """
    Generate a temporal workload.

    Parameters
    ----------
    num_nodes : int
        The number of nodes in the network.
    num_requests : int
        The number of requests to generate.
    dim : int, default=1
        The number of distinct nodes in each request.
    repeat_prob : float, default=0.5
        The probability of repeating the previous request.
    seed : int | None, default=None
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Shape (num_requests,) when dim is 1, otherwise (num_requests, dim).
    """
    return TemporalWorkload(
        num_nodes,
        num_requests,
        dim,
        repeat_prob,
        seed,
    ).generate()
