"""Generate temporal workloads for trees and networks."""

from __future__ import annotations

from operator import index

import numpy as np


class TemporalWorkload:
    """
    Generate requests with temporal locality.

    Parameters
    ----------
    num_nodes : int
        Number of nodes, with identifiers from 0 to num_nodes - 1.
    num_requests : int
        Number of requests to generate. Zero gives an empty sequence.
    dim : int, default=1
        Number of distinct nodes per request. Use 1 for single-key accesses
        and 2 for ordered sender and receiver pairs.
    repeat_prob : float, default=0.5
        Probability of copying the previous ordered request.
    seed : int | None, default=None
        Non-negative seed for reproducible sampling. None uses fresh entropy.

    Methods
    -------
    generate(seed=None)
        Return a new sequence using the stored seed or a one-call override.

    Notes
    -----
    The first request is uniform. Each later request either copies the
    previous row or draws a fresh uniform sample without replacement.
    A fresh sample can match the previous row by chance.
    """

    def __init__(
        self,
        num_nodes: int,
        num_requests: int,
        dim: int = 1,
        repeat_prob: float = 0.5,
        seed: int | None = None,
    ) -> None:
        """Validate the workload parameters and store them for generation."""
        num_nodes = index(num_nodes)
        num_requests = index(num_requests)
        dim = index(dim)
        if num_nodes < 1:
            raise ValueError("num_nodes must be at least 1")
        if num_requests < 0:
            raise ValueError("num_requests must be non-negative")
        if not 1 <= dim <= num_nodes:
            raise ValueError("dim must be between 1 and num_nodes")
        if not 0 <= repeat_prob <= 1:
            raise ValueError("repeat_prob must be between 0 and 1")

        self.num_nodes = num_nodes
        self.num_requests = num_requests
        self.dim = dim
        self.repeat_prob = repeat_prob
        self.seed = seed

    def generate(self, seed: int | None = None) -> np.ndarray:
        """
        Generate a sequence of temporal requests.

        Parameters
        ----------
        seed : int | None, default=None
            Override the stored seed for this call only. Each call starts
            a new generator, so a fixed seed reproduces the sequence.

        Returns
        -------
        np.ndarray
            Integer array of shape (num_requests,) for dim=1 or
            (num_requests, dim) for larger requests.
        """
        rng = np.random.default_rng(self.seed if seed is None else seed)
        workload = np.empty((self.num_requests, self.dim), dtype=int)

        for i in range(self.num_requests):
            if i > 0 and rng.random() < self.repeat_prob:
                workload[i] = workload[i - 1]
            else:
                workload[i] = rng.choice(self.num_nodes, size=self.dim, replace=False)

        return workload[:, 0] if self.dim == 1 else workload


def generate_temporal_workload(
    num_nodes: int,
    num_requests: int,
    dim: int = 1,
    repeat_prob: float = 0.5,
    seed: int | None = None,
) -> np.ndarray:
    """
    Generate requests with temporal locality.

    Parameters
    ----------
    num_nodes : int
        Number of nodes, with identifiers from 0 to num_nodes - 1.
    num_requests : int
        Number of requests to generate. Zero gives an empty sequence.
    dim : int, default=1
        Number of distinct nodes per request. Use 1 for single-key accesses
        and 2 for ordered sender and receiver pairs.
    repeat_prob : float, default=0.5
        Probability of copying the previous ordered request.
    seed : int | None, default=None
        Non-negative seed for reproducible sampling. None uses fresh entropy.

    Returns
    -------
    np.ndarray
        Integer array of shape (num_requests,) for dim=1 or
        (num_requests, dim) for larger requests.

    See Also
    --------
    TemporalWorkload : Sampling rules and reusable generator.
    """
    return TemporalWorkload(num_nodes, num_requests, dim, repeat_prob, seed).generate()
