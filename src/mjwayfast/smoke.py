"""No-training, CPU-only executable check with a small persistent output dataset."""

import numpy as np

from .collection import collect, write_json
from .config import CollectionConfig, SceneConfig
from .control import NMPC, ConstantField
from .labels import label_distribution, prepare


def smoke(output, check_network=False):
    config = CollectionConfig(duration=4, width=106, height=60)
    for seed in [0, 8, 9]:
        collect(output, SceneConfig(seed=seed), config)
    labels = prepare(output)
    histogram, weights, nu = label_distribution(output)
    controller = NMPC(horizon=6, max_iterations=12)
    result = controller.solve([0, 0, 0], [0.8, 0], ConstantField())
    if result.command[0] <= 0.05 or not np.isfinite(result.trajectory).all():
        raise RuntimeError("Controller did not produce valid forward motion")
    report = {
        "training_run": False,
        "device": "cpu",
        "renderer": "ray",
        "labels": labels,
        "training_histogram": histogram.tolist(),
        "weights": weights.tolist(),
        "mean_angular_traction": nu,
        "controller_command": result.command.tolist(),
    }
    if check_network:
        import torch

        from .network import TravNet

        torch.set_num_threads(4)
        model = TravNet().cpu().eval()
        with torch.inference_mode():
            prediction = model(torch.zeros(1, 3, 240, 424), torch.zeros(1, 1, 240, 424))
        if prediction.shape != (1, 1, 240, 424) or not torch.isfinite(prediction).all():
            raise RuntimeError("Invalid network output")
        report["untrained_forward_shape"] = list(prediction.shape)
    write_json(output / "smoke_report.json", report)
    return report
