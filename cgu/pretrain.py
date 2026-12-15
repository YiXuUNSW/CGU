import copy

import torch
import torch.nn.functional as F

from cgu.data import message_graph
from cgu.metrics import edge_probabilities, ranking_metrics
from cgu.models import Backbone, edge_scores


def build_backbone(config, task):
    return Backbone(
        config["backbone"], task.features.shape[1], config["hidden_dim"], config["output_dim"]
    ).to(task.features.device)


def sample_training_negatives(task, count, generator):
    device = task.features.device
    batches, num_sampled = [], 0
    while num_sampled < count:
        size = (int(1.2 * (count - num_sampled)) + 128,)
        source = torch.randint(0, task.num_nodes, size, device=device, generator=generator)
        target = torch.randint(0, task.num_nodes, size, device=device, generator=generator)
        edges = torch.stack([torch.minimum(source, target), torch.maximum(source, target)])
        known = torch.isin(edges[0] * task.num_nodes + edges[1], task.known_edge_keys)
        edges = edges[:, (source != target) & ~known]
        batches.append(edges)
        num_sampled += edges.shape[1]
    return torch.cat(batches, dim=1)[:, :count]


def link_prediction_loss(output, positive_edges, negative_edges):
    positive_logits = edge_scores(output, *positive_edges)
    negative_logits = edge_scores(output, *negative_edges)
    logits = torch.cat([positive_logits, negative_logits])
    labels = torch.cat([torch.ones_like(positive_logits), torch.zeros_like(negative_logits)])
    return F.binary_cross_entropy_with_logits(logits, labels)


def validate(model, task, graph):
    with torch.no_grad():
        output = model(task.features, graph)[1]
    loss = link_prediction_loss(output, task.validation_edges, task.validation_negatives).item()
    auc, _ = ranking_metrics(
        edge_probabilities(output, task.validation_edges),
        edge_probabilities(output, task.validation_negatives),
    )
    return loss, auc


def pretrain_backbone(config, task):
    settings = config["pretraining"]
    torch.manual_seed(config["seed"])
    generator = torch.Generator(device=task.features.device).manual_seed(config["seed"])
    model = build_backbone(config, task)
    graph = message_graph(task.train_edges)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    best_key, best_state = None, None
    for step in range(1, settings["steps"] + 1):
        output = model(task.features, graph)[1]
        negatives = sample_training_negatives(task, task.train_edges.shape[1], generator)
        loss = link_prediction_loss(output, task.train_edges, negatives)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % settings["validation_interval"] == 0:
            validation_loss, validation_auc = validate(model, task, graph)
            key = (validation_loss, -validation_auc, step)
            if best_key is None or key < best_key:
                best_key, best_state = key, copy.deepcopy(model.state_dict())
            if step % settings["log_interval"] == 0:
                print(
                    f"pretrain {step:>5} loss {loss.item():.4f} "
                    f"val_loss {validation_loss:.4f} val_auc {validation_auc:.4f}",
                    flush=True,
                )
    model.load_state_dict(best_state)
    print(f"selected step {best_key[2]} val_loss {best_key[0]:.4f} val_auc {-best_key[1]:.4f}")
    return model
