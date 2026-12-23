"""Run the spatio-temporal star-tracking demonstration and optional comparison."""

from __future__ import annotations

import argparse
import pathlib

import torch

import evaluate
from visualize import render_video

ROOT = pathlib.Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=pathlib.Path, default=ROOT / "star_tracking_10x.mp4"
    )
    parser.add_argument(
        "--verification", type=pathlib.Path, default=ROOT / "verification.txt"
    )
    parser.add_argument("--start-s", type=float, default=120.0)
    parser.add_argument("--end-s", type=float, default=150.0)
    parser.add_argument("--speed", type=float, default=10.0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--verify", action="store_true", help="write the angle-specific comparison"
    )
    parser.add_argument("--no-video", action="store_true", help="run inference only")
    args = parser.parse_args()

    metadata, config = evaluate.model_configuration()
    width, height = metadata["dimensions"]
    shape = torch.Size([2, height, width])
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    results, tracker = evaluate.run_inference(
        args.start_s,
        args.end_s,
        shape,
        config,
        device,
        include_temporal=not args.no_video,
    )
    if args.verify:
        control_results, control_tracker = evaluate.control_inference(
            args.start_s, args.end_s, shape, device
        )
        report = evaluate.comparison_report(
            results, tracker, config, control_results, control_tracker
        )
        args.verification.parent.mkdir(parents=True, exist_ok=True)
        args.verification.write_text(report)
    else:
        report = evaluate.summary(results, tracker, config)
    print(report, end="")

    if not args.no_video:
        output = render_video(
            results, args.output, args.start_s, args.end_s, args.speed
        )
        print(f"wrote {output}")
        print(f"wrote {output.with_name(output.stem + '_poster.png')}")
    if args.verify:
        print(f"wrote {args.verification}")


if __name__ == "__main__":
    main()
