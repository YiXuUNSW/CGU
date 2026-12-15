import hashlib
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.datasets import CitationFull
from torch_geometric.transforms import NormalizeFeatures


@dataclass
class UnlearningTask:
    num_nodes: int
    features: torch.Tensor
    known_edge_keys: torch.Tensor
    train_edges: torch.Tensor
    validation_edges: torch.Tensor
    validation_negatives: torch.Tensor
    test_edges: torch.Tensor
    test_negatives: torch.Tensor
    forget_edges: torch.Tensor
    retain_edges: torch.Tensor
    local_retain_edges: torch.Tensor
    flow_nodes: tuple
    fidelity_nodes: tuple
    anchors: torch.Tensor
    candidate_offsets: torch.Tensor
    candidate_counts: torch.Tensor
    candidates: torch.Tensor
    forget_draws: np.ndarray


def random_stream(seed, dataset, purpose):
    entropy = [
        int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
        for name in (dataset, purpose)
    ]
    return np.random.default_rng([seed, *entropy])


def edge_keys(edges, num_nodes):
    return edges[:, 0] * num_nodes + edges[:, 1]


def edges_from_keys(keys, num_nodes):
    return np.stack([keys // num_nodes, keys % num_nodes], axis=1)


def canonical_edges(edge_index, num_nodes):
    source, target = edge_index.numpy()
    edges = np.stack([np.minimum(source, target), np.maximum(source, target)], axis=1)
    edges = edges[source != target]
    return edges_from_keys(np.unique(edge_keys(edges, num_nodes)), num_nodes)


def sample_heldout_negatives(generator, num_nodes, count, excluded_keys):
    keys = np.empty(0, dtype=np.int64)
    while len(keys) < count:
        size = 2 * (count - len(keys)) + 64
        source = generator.integers(0, num_nodes, size)
        target = generator.integers(0, num_nodes, size)
        sampled = np.minimum(source, target) * num_nodes + np.maximum(source, target)
        sampled = sampled[(source != target) & ~np.isin(sampled, excluded_keys)]
        keys = np.concatenate([keys, sampled])
        first_positions = np.unique(keys, return_index=True)[1]
        keys = keys[np.sort(first_positions)][:count]
    return edges_from_keys(keys, num_nodes)


def adjacency_matrix(edges, num_nodes):
    source = np.concatenate([edges[:, 0], edges[:, 1]])
    target = np.concatenate([edges[:, 1], edges[:, 0]])
    values = np.ones(len(source), dtype=np.float32)
    return sp.csr_matrix((values, (source, target)), shape=(num_nodes, num_nodes))


def expand_region(adjacency, region):
    return region | (adjacency @ region.astype(np.float32) > 0)


def ranking_candidates(retain_edges, forget_edges, region_nodes, num_nodes):
    adjacency = adjacency_matrix(retain_edges, num_nodes)
    neighbors = adjacency[region_nodes]
    reachable = (neighbors @ adjacency + neighbors)[:, region_nodes] > 0
    excluded = adjacency_matrix(forget_edges, num_nodes) + sp.identity(num_nodes, format="csr")
    excluded = excluded[region_nodes][:, region_nodes] > 0
    candidates = (reachable > excluded).tocsr()
    candidates.sort_indices()
    counts = np.diff(candidates.indptr)
    eligible = counts >= 2
    return (
        region_nodes[eligible],
        candidates.indptr[:-1][eligible],
        counts[eligible],
        region_nodes[candidates.indices],
    )


def message_graph(edges):
    return torch.cat([edges, edges.flip(0)], dim=1)


def load_task(config, data_dir, device):
    name, seed = config["dataset"], config["seed"]
    graph = CitationFull(data_dir, name, transform=NormalizeFeatures())[0]
    num_nodes = graph.num_nodes
    edges = canonical_edges(graph.edge_index, num_nodes)
    known_keys = edge_keys(edges, num_nodes)

    order = random_stream(seed, name, "split").permutation(len(edges))
    num_test = int(config["test_ratio"] * len(edges))
    num_validation = int(config["validation_ratio"] * len(edges))
    test_ids, validation_ids, train_ids = np.split(order, [num_test, num_test + num_validation])
    test_edges = edges[np.sort(test_ids)]
    validation_edges = edges[np.sort(validation_ids)]
    train_edges = edges[np.sort(train_ids)]

    negative_stream = random_stream(seed, name, "heldout_negatives")
    test_negatives = sample_heldout_negatives(negative_stream, num_nodes, num_test, known_keys)
    excluded_keys = np.concatenate([known_keys, edge_keys(test_negatives, num_nodes)])
    validation_negatives = sample_heldout_negatives(
        negative_stream, num_nodes, num_validation, excluded_keys
    )

    num_forget = int(config["deletion_ratio"] * len(train_edges))
    forgotten = np.zeros(len(train_edges), dtype=bool)
    deletion_stream = random_stream(seed, name, "deletion_uniform")
    forgotten[deletion_stream.choice(len(train_edges), num_forget, replace=False)] = True
    forget_edges, retain_edges = train_edges[forgotten], train_edges[~forgotten]

    adjacency = adjacency_matrix(train_edges, num_nodes)
    endpoints = np.zeros(num_nodes, dtype=bool)
    endpoints[forget_edges] = True
    one_hop = expand_region(adjacency, endpoints)
    two_hop = expand_region(adjacency, one_hop)
    anchors, offsets, counts, candidates = ranking_candidates(
        retain_edges, forget_edges, np.flatnonzero(two_hop), num_nodes
    )

    draw_stream = random_stream(seed, name, "ft_retained_draws_all")
    forget_draws = np.stack([
        draw_stream.choice(len(retain_edges), num_forget, replace=False)
        for _ in range(config["evaluation"]["forget_draws"])
    ])

    def to_tensor(array):
        return torch.as_tensor(array, dtype=torch.long, device=device)

    def to_edge_tensor(array):
        return to_tensor(array).t().contiguous()

    return UnlearningTask(
        num_nodes=num_nodes,
        features=graph.x.to(device),
        known_edge_keys=to_tensor(known_keys),
        train_edges=to_edge_tensor(train_edges),
        validation_edges=to_edge_tensor(validation_edges),
        validation_negatives=to_edge_tensor(validation_negatives),
        test_edges=to_edge_tensor(test_edges),
        test_negatives=to_edge_tensor(test_negatives),
        forget_edges=to_edge_tensor(forget_edges),
        retain_edges=to_edge_tensor(retain_edges),
        local_retain_edges=to_edge_tensor(retain_edges[two_hop[retain_edges].all(axis=1)]),
        flow_nodes=tuple(to_tensor(np.flatnonzero(region)) for region in (one_hop, two_hop)),
        fidelity_nodes=tuple(
            to_tensor(np.flatnonzero(region & ~endpoints)) for region in (one_hop, two_hop)
        ),
        anchors=to_tensor(anchors),
        candidate_offsets=to_tensor(offsets),
        candidate_counts=to_tensor(counts),
        candidates=to_tensor(candidates),
        forget_draws=forget_draws,
    )
