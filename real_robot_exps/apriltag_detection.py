"""Shared AprilTag detection helpers and a standalone live tag printer.

Library use:
    detector = make_detector()
    pipeline, camera_params = init_realsense_camera()
    tags = detect_tags(detector, frame_bgr, camera_params, decision_margin=3.0)

Standalone use (prints every detected tag's pose in the camera frame, or
relative to the reference tag with --relative-to-reference):
    python -m real_robot_exps.apriltag_detection
    python -m real_robot_exps.apriltag_detection --ids 0 1 7 --relative-to-reference
    python -m real_robot_exps.apriltag_detection --rviz --launch-rviz   # live RViz debugging
    python -m real_robot_exps.apriltag_detection --all-families          # any AprilTag family
    python -m real_robot_exps.apriltag_detection --families tag36h11 tag25h9
"""

from __future__ import annotations

import argparse
import atexit
import re
import time
from typing import Iterable

import cv2
import numpy as np
from pupil_apriltags import Detector
from scipy.spatial.transform import Rotation

TAG_FAMILY = "tag36h11"
TAG_SIZE_M = 0.0170
REFERENCE_TAG_ID = 1

# Families that load quickly (<~200 MB each). tagCircle49h12, tagStandard52h13 and
# tagCustom48h12 each need 4-7 GB of RAM for their decode tables, so they are only
# used when named explicitly with --families.
LIGHT_FAMILIES = ("tag36h11", "tag25h9", "tag16h5", "tagCircle21h7", "tagStandard41h12")
HEAVY_FAMILIES = ("tagCircle49h12", "tagStandard52h13", "tagCustom48h12")
ALL_FAMILIES = LIGHT_FAMILIES + HEAVY_FAMILIES
# Families with few code bits: a 1-2 bit error decode is usually image noise.
EXACT_MATCH_FAMILIES = ("tag16h5", "tag25h9", "tagCircle21h7")


def make_detector(nthreads: int = 24, family: str = TAG_FAMILY) -> Detector:
    # pupil_apriltags 1.0.4 only registers the first matching family from a
    # space-separated `families` string, so each Detector gets exactly one family.
    return Detector(
        families=family,
        quad_decimate=1.0,
        nthreads=nthreads,
        refine_edges=1,
        quad_sigma=0.2,
        decode_sharpening=1.0,
    )


def init_realsense_camera(
    camera_fps: int = 15,
    width: int = 1280,
    height: int = 720,
    exposure: int = 100,
):
    """Start a RealSense color stream with fixed exposure; returns (pipeline, (fx, fy, cx, cy))."""
    import pyrealsense2 as rs

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, camera_fps)
    profile = pipeline.start(config)
    sensor = profile.get_device().query_sensors()[1]
    sensor.set_option(rs.option.enable_auto_exposure, 0)
    sensor.set_option(rs.option.exposure, exposure)
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    camera_params = (intr.fx, intr.fy, intr.ppx, intr.ppy)
    return pipeline, camera_params


def detect_tags(
    detector: Detector,
    frame_bgr: np.ndarray,
    camera_params,
    decision_margin: float,
    allowed_ids: Iterable[int] | None = None,
    tag_size_m: float = TAG_SIZE_M,
) -> dict:
    """Detect tags with pose estimation; returns {tag_id: detection} above the margin."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    raw_tags = detector.detect(
        gray,
        estimate_tag_pose=True,
        camera_params=camera_params,
        tag_size=tag_size_m,
    )
    allowed = None if allowed_ids is None else set(allowed_ids)
    return {
        tag.tag_id: tag
        for tag in raw_tags
        if tag.decision_margin > decision_margin and (allowed is None or tag.tag_id in allowed)
    }


def make_family_detectors(families: Iterable[str], nthreads: int = 24) -> dict[str, Detector]:
    unknown = [f for f in families if f not in ALL_FAMILIES]
    if unknown:
        raise ValueError(f"Unknown tag families {unknown}; choose from {list(ALL_FAMILIES)}")
    # pupil_apriltags 1.0.4 intermittently corrupts the heap when several
    # Detectors are created and freed in one process, so family detectors are
    # built once, cached for the process lifetime and never freed.
    for family in families:
        if (family, nthreads) not in _FAMILY_DETECTOR_CACHE:
            _FAMILY_DETECTOR_CACHE[(family, nthreads)] = make_detector(nthreads=nthreads, family=family)
    return {family: _FAMILY_DETECTOR_CACHE[(family, nthreads)] for family in families}


def _leak_cached_detectors() -> None:
    # Skip Detector.__del__ at interpreter exit; the OS reclaims the memory.
    for detector in _FAMILY_DETECTOR_CACHE.values():
        detector.tag_detector_ptr = None


_FAMILY_DETECTOR_CACHE: dict[tuple[str, int], Detector] = {}
atexit.register(_leak_cached_detectors)


def _solve_tag_pose(tag, camera_params, tag_size_m: float) -> bool:
    """Set tag.pose_R / tag.pose_t with the apriltag corner convention; False if the solve fails
    or lands behind the camera."""
    half = tag_size_m / 2.0
    object_pts = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], dtype=np.float64)
    fx, fy, cx, cy = camera_params
    camera_matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        object_pts, np.asarray(tag.corners, dtype=np.float64), camera_matrix, None, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    if not ok or tvec[2, 0] <= 0.0:
        return False
    tag.pose_R = cv2.Rodrigues(rvec)[0]
    tag.pose_t = tvec.reshape(3, 1)
    return True


def _family_bits(family: str) -> int:
    match = re.search(r"(\d+)h\d+$", family)
    return int(match.group(1)) if match else 0


def detect_tags_any_family(
    detectors: dict[str, Detector],
    frame_bgr: np.ndarray,
    camera_params,
    decision_margin: float,
    allowed_ids: Iterable[int] | None = None,
    tag_size_m: float = TAG_SIZE_M,
) -> list:
    """Run one detector per family and merge; returns detections sorted by (family, id).

    Small families decode random image texture as tags (pupil_apriltags accepts
    up to 2 bit errors), so EXACT_MATCH_FAMILIES only keep 0-bit-error decodes.
    When detections from different families overlap, the one from the family
    with more code bits wins. tag36h11 uses the library pose (same numbers as
    the rest of the pipeline); other families get an OpenCV IPPE pose after
    filtering, which avoids running pose estimation on every noise candidate.
    Every family uses the same tag_size_m, so distances are only right for tags
    of that size.
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    allowed = None if allowed_ids is None else set(allowed_ids)
    candidates = []
    for family, detector in detectors.items():
        library_pose = family == TAG_FAMILY
        for tag in detector.detect(
            gray, estimate_tag_pose=library_pose, camera_params=camera_params, tag_size=tag_size_m
        ):
            if tag.decision_margin <= decision_margin or (allowed is not None and tag.tag_id not in allowed):
                continue
            if family in EXACT_MATCH_FAMILIES and tag.hamming != 0:
                continue
            if not library_pose and not _solve_tag_pose(tag, camera_params, tag_size_m):
                continue
            tag.tag_family = family
            candidates.append(tag)

    candidates.sort(key=lambda t: (_family_bits(t.tag_family), t.decision_margin), reverse=True)
    kept = []
    for tag in candidates:
        side_px = float(np.min(np.linalg.norm(np.roll(tag.corners, -1, axis=0) - tag.corners, axis=1)))
        if all(np.linalg.norm(tag.center - other.center) > 0.5 * side_px for other in kept):
            kept.append(tag)
    return sorted(kept, key=lambda t: (t.tag_family, t.tag_id))


def tag_label(tag) -> str:
    """Short name: `<id>` for the default family, `<family>:<id>` otherwise."""
    family = getattr(tag, "tag_family", TAG_FAMILY)
    if isinstance(family, bytes):
        family = family.decode()
    return str(tag.tag_id) if family == TAG_FAMILY else f"{family}:{tag.tag_id}"


def tag_frame_name(tag) -> str:
    """TF child frame: `tag_<id>` for the default family, `<family>_<id>` otherwise."""
    label = tag_label(tag)
    return f"tag_{label}" if ":" not in label else label.replace(":", "_")


def find_reference_tag(tags: Iterable):
    for tag in tags:
        if tag.tag_id == REFERENCE_TAG_ID and tag_label(tag) == str(REFERENCE_TAG_ID):
            return tag
    return None


def tag_pose_in_reference(tag, ref_tag) -> tuple[np.ndarray, np.ndarray]:
    """Express a camera-frame tag pose in the reference tag's frame; returns (pos, rot)."""
    r_ref_inv = ref_tag.pose_R.T
    pos = (r_ref_inv @ (tag.pose_t - ref_tag.pose_t)).reshape(3)
    rot = r_ref_inv @ tag.pose_R
    return pos, rot


def _format_pose(pos: np.ndarray, rot: np.ndarray) -> str:
    rpy = Rotation.from_matrix(rot).as_euler("xyz", degrees=True)
    return (
        f"pos_m=[{pos[0]:+.4f}, {pos[1]:+.4f}, {pos[2]:+.4f}] "
        f"rpy_deg=[{rpy[0]:+7.2f}, {rpy[1]:+7.2f}, {rpy[2]:+7.2f}]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Print live AprilTag detections from the RealSense camera")
    parser.add_argument("--ids", type=int, nargs="*", default=None,
                        help="Only report these tag IDs, in every family (default: all)")
    parser.add_argument("--families", nargs="+", default=[TAG_FAMILY], choices=ALL_FAMILIES,
                        help=f"AprilTag families to detect (default: {TAG_FAMILY})")
    parser.add_argument("--all-families", action="store_true",
                        help=f"Detect {', '.join(LIGHT_FAMILIES)} (heavy families must be named with --families)")
    parser.add_argument("--relative-to-reference", action="store_true",
                        help=f"Report poses in the reference tag (id {REFERENCE_TAG_ID}) frame")
    parser.add_argument("--decision-margin", type=float, default=3.0)
    parser.add_argument("--tag-size-m", type=float, default=TAG_SIZE_M)
    parser.add_argument("--frames", type=int, default=0, help="Stop after N frames (0 = run until Ctrl-C)")
    parser.add_argument("--print-every", type=float, default=0.5, help="Seconds between printouts")
    parser.add_argument("--camera-fps", type=int, default=15)
    parser.add_argument("--camera-width", type=int, default=1280)
    parser.add_argument("--camera-height", type=int, default=720)
    parser.add_argument("--exposure", type=int, default=100)
    parser.add_argument("--rviz", action="store_true",
                        help="Also publish TF / markers / annotated image over ROS2 (see apriltag_rviz.py)")
    parser.add_argument("--launch-rviz", action="store_true", help="Start rviz2 with apriltag_debug.rviz (implies --rviz)")
    parser.add_argument("--base-frame", default="base")
    parser.add_argument("--camera-frame", default="camera_color_optical_frame")
    parser.add_argument("--no-image", action="store_true", help="With --rviz, skip the annotated image topic")
    args = parser.parse_args()
    args.rviz = args.rviz or args.launch_rviz
    families = list(dict.fromkeys(LIGHT_FAMILIES if args.all_families else args.families))
    heavy = [f for f in families if f in HEAVY_FAMILIES]
    if heavy:
        print(f"warning: {heavy} need 4-7 GB RAM each and take a few seconds to load")

    allowed_ids = None
    if args.ids:
        allowed_ids = set(args.ids)
        if args.relative_to_reference:
            allowed_ids.add(REFERENCE_TAG_ID)

    detectors = make_family_detectors(families)
    print(f"families: {families}")
    pipeline, camera_params = init_realsense_camera(
        args.camera_fps, args.camera_width, args.camera_height, args.exposure
    )
    print(f"camera_params (fx, fy, cx, cy) = {tuple(round(float(v), 3) for v in camera_params)}")

    ros_node = rviz_proc = None
    if args.rviz:
        from real_robot_exps import apriltag_rviz

        ros_node = apriltag_rviz.init_ros_publisher(
            base_frame=args.base_frame,
            camera_frame=args.camera_frame,
            tag_size_m=args.tag_size_m,
            publish_image=not args.no_image,
        )
        if args.launch_rviz:
            rviz_proc = apriltag_rviz.launch_rviz()

    frame_count = 0
    last_print = 0.0
    try:
        while args.frames <= 0 or frame_count < args.frames:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            frame_count += 1
            frame = np.asanyarray(color_frame.get_data())
            tags = detect_tags_any_family(
                detectors, frame, camera_params, args.decision_margin, allowed_ids, args.tag_size_m
            )
            if ros_node is not None:
                ros_node.publish(tags, frame)

            now = time.time()
            if now - last_print < args.print_every:
                continue
            last_print = now

            print(f"--- frame {frame_count}  tags={[tag_label(t) for t in tags]}")
            ref_tag = find_reference_tag(tags)
            if args.relative_to_reference and ref_tag is None:
                print(f"  reference tag {REFERENCE_TAG_ID} ({TAG_FAMILY}) not visible")
                continue
            for tag in tags:
                if args.relative_to_reference:
                    if tag is ref_tag:
                        continue
                    pos, rot = tag_pose_in_reference(tag, ref_tag)
                else:
                    pos, rot = tag.pose_t.reshape(3), tag.pose_R
                print(f"  id={tag_label(tag):<20s} margin={tag.decision_margin:6.1f} {_format_pose(pos, rot)}")
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        if ros_node is not None:
            apriltag_rviz.shutdown_ros_publisher(ros_node)
        if rviz_proc is not None:
            rviz_proc.terminate()


if __name__ == "__main__":
    main()
