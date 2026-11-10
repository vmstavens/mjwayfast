"""Command-line entry points. Only the train command runs optimization of weights."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .config import CollectionConfig, SceneConfig


def seeds(value):
    result = []
    for item in value.split(","):
        if ":" in item:
            start, stop = map(int, item.split(":"))
            result.extend(range(start, stop))
        else:
            result.append(int(item))
    if not result or min(result) < 0 or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("Use distinct nonnegative seeds, e.g. 0:20 or 0,8,9")
    return result


def parser():
    cli = argparse.ArgumentParser(
        description="MuJoCo WayFAST pipeline; no automatic training/GPU use"
    )
    sub = cli.add_subparsers(dest="command", required=True)
    collect = sub.add_parser(
        "collect", help="Record contact-driven episodes and estimated traction"
    )
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--seeds", type=seeds, default=[0])
    collect.add_argument("--duration", type=float, default=30)
    collect.add_argument("--width", type=int, default=424)
    collect.add_argument("--height", type=int, default=240)
    collect.add_argument("--renderer", choices=["ray", "gl"], default="ray")
    collect.add_argument("--stereo", action="store_true", help="Also record right and rear RGB-D")
    collect.add_argument("--no-obstacles", action="store_true")
    collect.add_argument("--no-patches", action="store_true")
    prepare = sub.add_parser("prepare", help="Project sparse self-supervised labels")
    prepare.add_argument("--data", type=Path, required=True)
    prepare.add_argument("--future-seconds", type=float, default=5)
    inspect = sub.add_parser("inspect", help="Report split counts and training label distribution")
    inspect.add_argument("--data", type=Path, required=True)
    train = sub.add_parser("train", help="EXPLICITLY train TravNet (never run by other commands)")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--learning-rate", type=float, default=1e-4)
    train.add_argument("--imagenet-weights", type=Path)
    train.add_argument("--resume", type=Path)
    train.add_argument("--seed", type=int, default=0)
    evaluate = sub.add_parser("evaluate", help="Evaluate a trained checkpoint on held-out worlds")
    evaluate.add_argument("--data", type=Path, required=True)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--split", choices=["val", "test"], default="test")
    evaluate.add_argument("--output", type=Path)
    nav = sub.add_parser("navigate", help="Close the estimator/perception/NMPC loop")
    nav.add_argument("--checkpoint", type=Path)
    nav.add_argument("--perception", choices=["learned", "blind"], default="learned")
    nav.add_argument("--seed", type=int, default=9)
    nav.add_argument("--duration", type=float, default=30)
    nav.add_argument("--goal", type=float, nargs=2, default=[2.5, 0], metavar=("X", "Y"))
    nav.add_argument("--renderer", choices=["ray", "gl"], default="ray")
    nav.add_argument("--viewer", action="store_true")
    nav.add_argument("--output", type=Path)
    nav.add_argument("--control-hz", type=int, choices=[2, 5, 10], default=5)
    for child in (train, evaluate, nav):
        child.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        child.add_argument("--torch-threads", type=int, default=4)
    smoke = sub.add_parser(
        "smoke", help="Small CPU-only collection/labels/control checks; NO training"
    )
    smoke.add_argument("--output", type=Path, required=True)
    smoke.add_argument(
        "--check-network", action="store_true", help="Untrained CPU forward pass only"
    )
    return cli


def configure_torch(threads):
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "This command needs optional dependencies: pip install '.[learn]'"
        ) from error
    if threads < 1:
        raise ValueError("torch-threads must be positive")
    torch.set_num_threads(threads)
    return torch


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "collect":
        from .collection import collect

        config = CollectionConfig(
            duration=args.duration,
            width=args.width,
            height=args.height,
            renderer=args.renderer,
            stereo=args.stereo,
        )
        for seed in args.seeds:
            scene = replace(
                SceneConfig(seed=seed), obstacles=not args.no_obstacles, patches=not args.no_patches
            )
            print(collect(args.output, scene, config), flush=True)
    elif args.command == "prepare":
        from .labels import prepare

        print(json.dumps(prepare(args.data, args.future_seconds), indent=2))
    elif args.command == "inspect":
        from .collection import episodes
        from .labels import label_distribution

        counts = {name: 0 for name in ["train", "val", "test"]}
        for _, metadata in episodes(args.data):
            counts[metadata["split"]] += 1
        try:
            histogram, weights, nu = label_distribution(args.data)
            distribution = {"histogram": histogram.tolist(), "weights": weights.tolist(), "nu": nu}
        except ValueError as error:
            distribution = {"message": str(error)}
        print(json.dumps({"world_counts": counts, **distribution}, indent=2))
    elif args.command == "train":
        configure_torch(args.torch_threads)
        from .learning import train

        print(
            train(
                args.data,
                args.output,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                device=args.device,
                imagenet_weights=args.imagenet_weights,
                seed=args.seed,
                resume=args.resume,
            )
        )
    elif args.command == "evaluate":
        configure_torch(args.torch_threads)
        from .learning import evaluate

        print(
            json.dumps(
                evaluate(args.data, args.checkpoint, args.split, args.device, args.output), indent=2
            )
        )
    elif args.command == "navigate":
        if args.perception == "learned":
            configure_torch(args.torch_threads)
        from .navigation import navigate

        print(
            json.dumps(
                navigate(
                    checkpoint=args.checkpoint,
                    seed=args.seed,
                    duration=args.duration,
                    goal=args.goal,
                    device=args.device,
                    renderer=args.renderer,
                    viewer=args.viewer,
                    perception=args.perception,
                    output=args.output,
                    control_hz=args.control_hz,
                ),
                indent=2,
            )
        )
    elif args.command == "smoke":
        from .smoke import smoke

        print(json.dumps(smoke(args.output, args.check_network), indent=2))
