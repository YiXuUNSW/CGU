import argparse
import json
import os
from pathlib import Path

import torch

from cgu.data import load_task
from cgu.metrics import evaluate
from cgu.pretrain import build_backbone, pretrain_backbone
from cgu.unlearn import build_unlearner, train_unlearner


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "configs" / "cora_gcn.json",
        help="Training and evaluation settings (default: Cora with GCN)",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--horizon", type=float)
    arguments = parser.parse_args()
    if arguments.horizon is not None and arguments.horizon < 0:
        parser.error("--horizon must be non-negative")
    return arguments


def load_weights(path, device):
    return torch.load(path, map_location=device, weights_only=True)


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    arguments = parse_arguments()
    config = json.loads(arguments.config.read_text())
    output_dir = arguments.output_dir / arguments.config.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    backbone_path, flow_path = output_dir / "backbone.pt", output_dir / "flow.pt"
    task = load_task(config, str(arguments.data_dir), torch.device(arguments.device))

    if arguments.evaluate_only:
        backbone = build_backbone(config, task)
        backbone.load_state_dict(load_weights(backbone_path, arguments.device))
        flow_weights = load_weights(flow_path, arguments.device)
        model = build_unlearner(config, task, backbone, flow_weights)
    else:
        backbone = pretrain_backbone(config, task)
        torch.save(backbone.state_dict(), backbone_path)
        model = train_unlearner(config, task, backbone)
        torch.save(model.flow_weights(), flow_path)

    horizon = config["evaluation"]["horizon"] if arguments.horizon is None else arguments.horizon
    with torch.no_grad():
        output = model(horizon)[1]
    results = {
        "dataset": config["dataset"],
        "backbone": config["backbone"],
        "seed": config["seed"],
        "train_steps": config["unlearning"]["train_steps"],
        "horizon": horizon,
        **evaluate(output, task),
    }
    (output_dir / f"results_T{horizon:g}.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
