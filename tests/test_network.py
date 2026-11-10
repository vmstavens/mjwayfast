"""CPU forward, loss and serialization checks only. No backward or optimizer steps."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mjwayfast.network import (  # noqa: E402
    TravNet,
    load_checkpoint,
    tensors,
    weighted_masked_loss,
)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(2)
    # Any accidental training or GPU transfer fails these checks immediately.
    monkeypatch.setattr(
        torch.Tensor, "backward", lambda *a, **k: pytest.fail("Training is forbidden")
    )
    monkeypatch.setattr(torch.Tensor, "cuda", lambda *a, **k: pytest.fail("GPU use is forbidden"))


def test_cpu_forward_and_checkpoint(tmp_path):
    model = TravNet().cpu().eval()
    image = np.zeros((60, 106, 3), np.uint8)
    rgb, depth = tensors(image, np.full((60, 106), 2.0, np.float32))
    with torch.inference_mode():
        prediction = model(rgb[None], depth[None])
    assert prediction.shape == (1, 1, 60, 106)
    assert torch.isfinite(prediction).all()
    assert (prediction >= 0).all() and (prediction <= 1).all()
    path = tmp_path / "synthetic-unit-test-checkpoint.pt"
    # Synthetic metadata exercises serialization; this is NOT a trained model.
    torch.save(
        {
            "format_version": 1,
            "architecture": "rgbd-resnet18-v1",
            "trained_epochs": 1,
            "model": model.state_dict(),
            "nu": 0.6,
        },
        path,
    )
    loaded, _ = load_checkpoint(path)
    with torch.inference_mode():
        actual = loaded(rgb[None], depth[None])
    assert torch.equal(actual, prediction)
    torch.save({"format_version": 1, "architecture": "rgbd-resnet18-v1", "trained_epochs": 0}, path)
    with pytest.raises(ValueError, match="completed training"):
        load_checkpoint(path)


def test_sparse_weighted_loss_has_no_unknown_supervision():
    predicted = torch.tensor([[[[0.8, 0.9], [0.4, 0.5]]]])
    label = torch.tensor([[[[1.0, 0.0], [0.2, 0.0]]]])
    mask = torch.tensor([[[[True, False], [True, False]]]])
    weights = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
    loss = weighted_masked_loss(predicted, label, mask, weights)
    assert loss.item() == pytest.approx((0.2 * 0.5 + 0.2 * 0.2) / 4)
    changed = predicted.clone()
    changed[~mask] = 999.0
    assert weighted_masked_loss(changed, label, mask, weights) == loss


def test_collected_dataset_to_network_metrics_without_training(tmp_path):
    from torch.utils.data import DataLoader

    from mjwayfast.collection import collect
    from mjwayfast.config import CollectionConfig, SceneConfig
    from mjwayfast.labels import prepare
    from mjwayfast.learning import TraversabilityDataset, metrics

    collect(tmp_path, SceneConfig(seed=8), CollectionConfig(duration=3, width=106, height=60))
    prepare(tmp_path)
    dataset = TraversabilityDataset(tmp_path, "val")
    report = metrics(TravNet().cpu().eval(), DataLoader(dataset, batch_size=2), "cpu")
    assert 0 <= report["mae"] <= 1
    assert report["pixels"] > 0
    with pytest.raises(ValueError, match="No usable samples"):
        TraversabilityDataset(tmp_path, "train")


def test_learned_runtime_wiring_with_untrained_forward_only(tmp_path, monkeypatch):
    """Exercise the runtime without claiming learned behavior or creating trained weights."""
    import mjwayfast.network as network
    from mjwayfast.navigation import navigate

    model = TravNet().cpu().eval()
    calls = []

    class UntrainedForwardOnly:
        metadata = {"nu": 0.6}

        def __init__(self, checkpoint, device):
            assert device == "cpu"

        def __call__(self, image, distance):
            calls.append(image.shape)
            rgb, depth = tensors(image, distance)
            with torch.inference_mode():
                return model(rgb[None], depth[None])[0, 0].numpy()

    monkeypatch.setattr(network, "Predictor", UntrainedForwardOnly)
    report = navigate(
        checkpoint="untrained-forward-test-only",
        duration=0.2,
        width=106,
        height=60,
        output=tmp_path / "runtime",
    )
    assert len(calls) == 2 and calls[0] == (60, 106, 3)
    assert report["elapsed_simulation_s"] == pytest.approx(0.2)
    with np.load(tmp_path / "runtime" / "navigation.npz") as data:
        assert data["state"].shape == (2, 7)
        assert np.isfinite(data["command"]).all()
