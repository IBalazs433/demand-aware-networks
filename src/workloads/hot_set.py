"""Generate hot-set workloads for trees and networks."""

from __future__ import annotations

from operator import index

import numpy as np


class HotSetWorkload:
    """
    Generate requests with a fixed set of frequently sampled nodes.

    Parameters
    ----------
    num_nodes : int
        Number of nodes, with identifiers from 0 to num_nodes - 1.
    num_requests : int
        Number of requests to generate. Zero gives an empty sequence.
    dim : int, default=1
        Number of distinct nodes per request. Use 1 for single-key accesses
        and 2 for ordered sender and receiver pairs.
    hot_set_frac : float, default=0.1
        Fraction of nodes in the hot set, rounded down to a whole node count.
    hot_set_prob : float, default=0.8
        Probability of choosing the hot set when both sets have unused nodes.
    seed : int | None, default=None
        Non-negative seed for reproducible sampling. None uses fresh entropy.

    Methods
    -------
    generate(seed=None)
        Return a new sequence using the stored seed or a one-call override.

    Notes
    -----
    Each call selects a uniform hot set of size floor(num_nodes * hot_set_frac).
    The remaining nodes form the cold set. Each endpoint is uniform within
    the chosen set, excluding earlier endpoints in the same request.
    If one set is empty or exhausted, the other supplies the next endpoint.
    Consequently, the observed hot fraction can differ from hot_set_prob
    when either set contains fewer than dim nodes.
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
        Generate a sequence of hot-set requests.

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

        size = int(self.num_nodes * self.hot_set_frac)
        nodes = rng.permutation(self.num_nodes)
        hot, cold = nodes[:size], nodes[size:]

        for row in workload:
            # Each pool's unused nodes occupy a prefix. Reset both lengths
            # for the next request. The order within a pool does not matter.
            h, c = len(hot), len(cold)
            for j in range(self.dim):
                if h and (not c or rng.random() < self.hot_set_prob):
                    h -= 1
                    pool, last = hot, h
                else:
                    c -= 1
                    pool, last = cold, c

                index = rng.integers(last + 1)
                pool[index], pool[last] = pool[last], pool[index]
                row[j] = pool[last]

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
    Generate requests with a fixed set of frequently sampled nodes.

    Parameters
    ----------
    num_nodes : int
        Number of nodes, with identifiers from 0 to num_nodes - 1.
    num_requests : int
        Number of requests to generate. Zero gives an empty sequence.
    dim : int, default=1
        Number of distinct nodes per request. Use 1 for single-key accesses
        and 2 for ordered sender and receiver pairs.
    hot_set_frac : float, default=0.1
        Fraction of nodes in the hot set, rounded down to a whole node count.
    hot_set_prob : float, default=0.8
        Probability of choosing the hot set when both sets have unused nodes.
    seed : int | None, default=None
        Non-negative seed for reproducible sampling. None uses fresh entropy.

    Returns
    -------
    np.ndarray
        Integer array of shape (num_requests,) for dim=1 or
        (num_requests, dim) for larger requests.

    See Also
    --------
    HotSetWorkload : Sampling rules and reusable generator.
    """
    return HotSetWorkload(
        num_nodes, num_requests, dim, hot_set_frac, hot_set_prob, seed,
    ).generate()
