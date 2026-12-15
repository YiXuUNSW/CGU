import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from cgu.models import edge_scores


def edge_probabilities(embeddings, edges):
    return torch.sigmoid(edge_scores(embeddings, *edges)).cpu().numpy()


def ranking_metrics(positive_scores, negative_scores):
    scores = np.concatenate([positive_scores, negative_scores])
    labels = np.concatenate([np.ones(len(positive_scores)), np.zeros(len(negative_scores))])
    return roc_auc_score(labels, scores), average_precision_score(labels, scores)


def evaluate(embeddings, task):
    retain_auc, retain_ap = ranking_metrics(
        edge_probabilities(embeddings, task.test_edges),
        edge_probabilities(embeddings, task.test_negatives),
    )
    forget_scores = edge_probabilities(embeddings, task.forget_edges)
    retained_scores = edge_probabilities(embeddings, task.retain_edges)
    draws = [ranking_metrics(retained_scores[draw], forget_scores) for draw in task.forget_draws]
    forget_auc, forget_ap = np.mean(draws, axis=0)
    return {
        "retain_auc": float(retain_auc),
        "retain_ap": float(retain_ap),
        "forget_auc": float(forget_auc),
        "forget_ap": float(forget_ap),
    }
