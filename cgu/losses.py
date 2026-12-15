import torch
import torch.nn.functional as F

from cgu.models import edge_scores


def sample_demotion_edges(task, samples_per_edge, generator):
    pool = task.local_retain_edges
    shape = (task.forget_edges.shape[1], samples_per_edge)
    index = torch.randint(0, pool.shape[1], shape, device=pool.device, generator=generator)
    return pool[:, index]


def sample_ranking_pairs(task, num_anchors, pairs_per_anchor, generator):
    device = task.anchors.device
    shape = (num_anchors, pairs_per_anchor)
    index = torch.randint(0, len(task.anchors), (num_anchors,), device=device, generator=generator)
    offsets = task.candidate_offsets[index].unsqueeze(1)
    counts = task.candidate_counts[index].unsqueeze(1)
    first = (torch.rand(shape, device=device, generator=generator) * counts).long()
    second = (torch.rand(shape, device=device, generator=generator) * (counts - 1)).long()
    second += second >= first
    anchors = task.anchors[index].unsqueeze(1)
    return anchors, task.candidates[offsets + first], task.candidates[offsets + second]


def local_fidelity_loss(embeddings, reference, fidelity_nodes):
    return sum(
        F.mse_loss(current[nodes], target[nodes])
        for current, target, nodes in zip(embeddings, reference, fidelity_nodes)
    )


def ranking_consistency_loss(output, reference, pairs, threshold, margin):
    anchors, first, second = pairs
    gap = edge_scores(output, anchors, first) - edge_scores(output, anchors, second)
    reference_gap = edge_scores(reference, anchors, first) - edge_scores(reference, anchors, second)
    informative = reference_gap.abs() > threshold
    hinge = F.relu(margin - reference_gap.sign() * gap) * informative
    pair_counts = informative.sum(dim=1)
    anchor_losses = hinge.sum(dim=1) / pair_counts.clamp(min=1)
    return anchor_losses.sum() / (pair_counts > 0).sum().clamp(min=1)


def score_demotion_loss(output, forget_edges, retained_edges, margin):
    forget_scores = edge_scores(output, *forget_edges).unsqueeze(1)
    retained_scores = edge_scores(output, *retained_edges)
    return F.relu(margin - (retained_scores - forget_scores)).mean()
