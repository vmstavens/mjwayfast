"""Explicit opt-in training/evaluation; importing or collecting never trains a model."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .collection import episodes, write_json
from .labels import label_distribution
from .network import TravNet, load_checkpoint, tensors, weighted_masked_loss


class TraversabilityDataset(Dataset):
    def __init__(self, root, split, augment=False):
        self.samples = []
        self.augment = augment
        for episode, meta in episodes(root):
            if meta["split"] != split:
                continue
            for frame in meta["frames"]:
                image = episode / "frames" / f"{frame['id']:06d}.npz"
                label = episode / "labels" / image.name
                if not label.exists():
                    raise ValueError(f"Missing labels: {label}; run prepare first")
                with np.load(label) as data:
                    if data["mask"].any():
                        self.samples.append((image, label))
        if not self.samples:
            raise ValueError(
                f"No usable samples for split {split}; collect its world seeds and prepare"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label_path = self.samples[index]
        with np.load(image_path) as image, np.load(label_path) as labels:
            rgb, depth = tensors(image["rgb"], image["depth"])
            target = torch.from_numpy(labels["label"].copy()).unsqueeze(0)
            mask = torch.from_numpy(labels["mask"].copy()).unsqueeze(0)
        if self.augment and torch.rand(()) < 0.5:
            rgb, depth, target, mask = [x.flip(-1) for x in [rgb, depth, target, mask]]
        return rgb, depth, target, mask


@torch.inference_mode()
def metrics(model, loader, device):
    model.eval()
    sums, counts = np.zeros(5), np.zeros(5, dtype=np.int64)
    for rgb, depth, label, mask in loader:
        prediction = model(rgb.to(device), depth.to(device)).cpu()
        error = abs(prediction - label).numpy()
        bins = (label.numpy() * 5).astype(int).clip(0, 4)
        for index in range(5):
            selected = mask.numpy() & (bins == index)
            sums[index] += error[selected].sum()
            counts[index] += selected.sum()
    total = int(counts.sum())
    if not total:
        raise ValueError("Evaluation split has no labeled pixels")
    return {
        "mae": float(sums.sum() / total),
        "pixels": total,
        "bin_mae": [float(s / n) if n else None for s, n in zip(sums, counts, strict=True)],
        "bin_counts": counts.tolist(),
    }


def train(
    root,
    output,
    *,
    epochs=30,
    batch_size=4,
    learning_rate=1e-4,
    device="cpu",
    imagenet_weights=None,
    seed=0,
    resume=None,
):
    """The sole entry point that computes gradients and updates parameters."""
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "last.pt").exists() and resume is None:
        raise FileExistsError(
            "Output already has a checkpoint; choose another directory or --resume"
        )
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    train_data = TraversabilityDataset(root, "train", augment=True)
    val_data = TraversabilityDataset(root, "val")
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_data, batch_size=batch_size)
    histogram, weights, nu = label_distribution(root)
    if np.count_nonzero(histogram) < 2:
        raise ValueError(
            "Training needs multiple occupied traction bins; collect varied driving/failure "
            "experiences. A single bin has zero weight under the paper's loss."
        )
    weights = torch.from_numpy(weights).to(device)
    start, best = 0, float("inf")
    if resume:
        model, old = load_checkpoint(resume, device)
        start, best = old["trained_epochs"], old["best_mae"]
        if not (output / "best.pt").exists():
            torch.save(old, output / "best.pt")
    else:
        model = TravNet(imagenet_weights=imagenet_weights).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    if resume:
        optimizer.load_state_dict(old["optimizer"])
        torch.set_rng_state(old["torch_rng"])
        generator.set_state(old["loader_rng"])
    history_path = output / "history.jsonl"
    for epoch in range(start, start + epochs):
        model.train()
        total_loss = 0.0
        for rgb, depth, label, mask in train_loader:
            rgb, depth, label, mask = [x.to(device) for x in (rgb, depth, label, mask)]
            optimizer.zero_grad(set_to_none=True)
            loss = weighted_masked_loss(model(rgb, depth), label, mask, weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()
        report = {
            "epoch": epoch + 1,
            "train_loss": total_loss / len(train_loader),
            "validation": metrics(model, val_loader, device),
        }
        improved = report["validation"]["mae"] < best
        best = min(best, report["validation"]["mae"])
        checkpoint = {
            "format_version": 1,
            "architecture": "rgbd-resnet18-v1",
            "trained_epochs": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_mae": best,
            "nu": nu,
            "histogram": histogram.tolist(),
            "bin_weights": weights.cpu().tolist(),
            "seed": seed,
            "torch_rng": torch.get_rng_state(),
            "loader_rng": generator.get_state(),
            "depth_max_m": 5.0,
            "training_root": str(Path(root).resolve()),
            "rgb_pretrained": bool(imagenet_weights) if not resume else old["rgb_pretrained"],
        }
        temporary = output / ".last.pt.partial"
        torch.save(checkpoint, temporary)
        temporary.replace(output / "last.pt")
        if improved:
            torch.save(checkpoint, output / "best.pt")
        with history_path.open("a") as stream:
            stream.write(json.dumps(report) + "\n")
        print(json.dumps(report), flush=True)
    return output / "best.pt"


def evaluate(root, checkpoint, split="test", device="cpu", output=None):
    model, _ = load_checkpoint(checkpoint, device)
    loader = DataLoader(TraversabilityDataset(root, split), batch_size=4)
    report = {"split": split, "checkpoint": str(checkpoint), **metrics(model, loader, device)}
    if output:
        write_json(output, report)
    return report
