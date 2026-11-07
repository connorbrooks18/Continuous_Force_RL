"""Record the RealSense colour stream to an MP4 until SIGINT/SIGTERM (one policy-eval trial).

policy_eval_session runs one of these per trial, from the grasp to the end of the drive
back. Next to ``<out>.mp4`` it writes ``<out>_frames.csv`` with each frame's wall-clock and
monotonic time (the same clocks as the trial npz, so data and video line up) and the
camera's own timestamp. Unlike at-tracking's Detecting.py it runs no detector and needs no
camera calibration; it must not run while another process holds the camera.

    python -m real_robot_exps.trial_video --out ~/policy_eval/s1/C01/sysid_r1
"""

from __future__ import annotations

import argparse
import csv
import signal
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output stem: writes <out>.mp4 and <out>_frames.csv")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30, choices=(6, 15, 30))
    args = p.parse_args(argv)

    import cv2
    import numpy as np
    import pyrealsense2 as rs

    stop = False

    def _stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    pipeline.start(config)  # auto exposure: this video is for people, not for tag detection
    writer = cv2.VideoWriter(str(out.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"),
                             float(args.fps), (args.width, args.height))
    if not writer.isOpened():
        pipeline.stop()
        print(f"could not open a video writer for {out.with_suffix('.mp4')}", flush=True)
        return 1
    n = 0
    with out.with_name(out.name + "_frames.csv").open("w", newline="", encoding="utf-8") as stream:
        rows = csv.writer(stream)
        rows.writerow(["frame", "t_wall", "t_mono", "camera_ms"])
        print(f"recording -> {out.with_suffix('.mp4')}", flush=True)
        try:
            while not stop:
                try:
                    frames = pipeline.wait_for_frames(1000)
                except RuntimeError:
                    continue  # frame timeout; keep waiting until told to stop
                color = frames.get_color_frame()
                if not color:
                    continue
                t_wall, t_mono = time.time(), time.monotonic()
                writer.write(np.asanyarray(color.get_data()))
                rows.writerow([n, f"{t_wall:.6f}", f"{t_mono:.6f}", f"{color.get_timestamp():.3f}"])
                n += 1
        finally:
            writer.release()
            pipeline.stop()
    print(f"wrote {n} frames", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
