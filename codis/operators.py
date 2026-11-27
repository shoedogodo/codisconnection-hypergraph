"""Alternative propagation operators built on the same co-disconnection matrix C (paper Sec. IV-E).

Each returns an (R x R) operator A; a map is computed on S @ A.T instead of S.
"""
import numpy as np
from .hypergraph import incidence, hgnn_operator


def partition_operator(labels):
    """Disjoint hyperedges: each region is replaced by its hyperedge mean."""
    return hgnn_operator(incidence(labels))


def overlapping_operator(C, labels, m=2):
    """Overlapping hyperedges: each region joins the hyperedges of its m nearest k-means centroids."""
    k = labels.max() + 1
    cent = np.array([C[labels == j].mean(0) for j in range(k)])
    d = ((C[:, None] - cent[None]) ** 2).sum(2)
    near = np.argsort(d, 1)[:, :m]
    H = np.zeros((len(C), k))
    for r, js in enumerate(near):
        H[r, js] = 1
    return hgnn_operator(H)


def knn_hypergraph_operator(C, k):
    """kNN hypergraph: one hyperedge per region containing it and its k most co-disconnected regions."""
    C = C.copy()
    np.fill_diagonal(C, np.inf)
    nn = np.argsort(-C, 1)[:, : k + 1]
    H = np.zeros((len(C), len(C)))
    for e, row in enumerate(nn):
        H[row, e] = 1
    return hgnn_operator(H)


def knn_graph_operator(C, k, steps=1):
    """Pairwise kNN graph with the symmetric-normalised GCN operator, applied `steps` times."""
    C = C.copy()
    np.fill_diagonal(C, -np.inf)
    nn = np.argsort(-C, 1)[:, :k]
    A = np.zeros_like(C)
    for i, row in enumerate(nn):
        A[i, row] = 1
    A = np.maximum(A, A.T) + np.eye(len(C))
    d = A.sum(1)
    A = A / np.sqrt(np.outer(d, d))
    return np.linalg.matrix_power(A, steps)
