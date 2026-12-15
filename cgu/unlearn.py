import math

import torch

from cgu.data import message_graph
from cgu.losses import (
    local_fidelity_loss,
    ranking_consistency_loss,
    sample_demotion_edges,
    sample_ranking_pairs,
    score_demotion_loss,
)
from cgu.models import CGU

SAMPLING_SEED_OFFSET = 7919


def initial_flow_weights(config):
    settings = config["unlearning"]
    generator = torch.Generator().manual_seed(config["seed"])
    weights = []
    for dim in (config["hidden_dim"], config["output_dim"]):
        if settings["initialization"] == "normal":
            scale = settings["initial_scale"] / math.sqrt(dim)
            weights.append(scale * torch.randn(dim, dim, generator=generator))
        else:
            weights.append(torch.full((dim, dim), settings["initial_scale"]))
    return weights


def build_unlearner(config, task, backbone, flow_weights):
    backbone.requires_grad_(False).eval()
    return CGU(
        backbone,
        task.features,
        message_graph(task.retain_edges),
        task.flow_nodes,
        flow_weights,
        config["unlearning"]["step_size"],
    ).to(task.features.device)


def cosine_multiplier(step, total_steps, minimum):
    return minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * step / total_steps))


def train_unlearner(config, task, backbone):
    settings = config["unlearning"]
    device = task.features.device
    model = build_unlearner(config, task, backbone, initial_flow_weights(config))
    with torch.no_grad():
        reference = backbone(task.features, message_graph(task.train_edges))
    generator = torch.Generator(device=device).manual_seed(config["seed"] + SAMPLING_SEED_OFFSET)
    parameters = [model.flow1.weight, model.flow2.weight]
    optimizer = torch.optim.Adam(parameters, lr=settings["learning_rate"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: cosine_multiplier(
            step, settings["schedule_steps"], settings["minimum_lr_ratio"]
        ),
    )
    for step in range(1, settings["train_steps"] + 1):
        hidden, output = model(settings["train_horizon"])
        retained_edges = sample_demotion_edges(task, settings["demotion_samples"], generator)
        ranking_pairs = sample_ranking_pairs(
            task, settings["ranking_anchors"], settings["ranking_pairs"], generator
        )
        local = local_fidelity_loss((hidden, output), reference, task.fidelity_nodes)
        rank = ranking_consistency_loss(
            output,
            reference[1],
            ranking_pairs,
            settings["ranking_threshold"],
            settings["ranking_margin"],
        )
        demote = score_demotion_loss(
            output, task.forget_edges, retained_edges, settings["demotion_margin"]
        )
        loss = (
            settings["lambda_local"] * local
            + settings["lambda_rank"] * rank
            + settings["lambda_demote"] * demote
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, settings["gradient_clip"])
        optimizer.step()
        scheduler.step()
        if step % settings["log_interval"] == 0:
            print(
                f"unlearn {step:>5} loss {loss.item():.4f} local {local.item():.5f} "
                f"rank {rank.item():.5f} demote {demote.item():.5f}",
                flush=True,
            )
    return model
