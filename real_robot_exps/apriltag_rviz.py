"""ROS2 / RViz publishing for live AprilTag debugging.

Used by ``python -m real_robot_exps.apriltag_detection --rviz``. Publishes:
- static TF  base_frame -> camera_frame (from CAMERA_TO_BASE_4X4_DEFAULT)
- TF         camera_frame -> tag_<id> for every detected tag (<family>_<id> for non-tag36h11)
- MarkerArray on /apriltag/markers (tag squares colored by decision margin + id labels)
- Image      on /apriltag/image_annotated (camera image with tag outlines and ids)

RViz: fixed frame = base_frame; add TF, MarkerArray and Image displays, or use
``--launch-rviz`` to open the bundled apriltag_debug.rviz config.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from real_robot_exps.apriltag_detection import TAG_FAMILY, TAG_SIZE_M, find_reference_tag, tag_frame_name, tag_label
from real_robot_exps.static_constants import CAMERA_TO_BASE_4X4_DEFAULT

RVIZ_CONFIG_PATH = Path(__file__).resolve().parent / "apriltag_debug.rviz"
DEFAULT_BASE_FRAME = "base"
DEFAULT_CAMERA_FRAME = "camera_color_optical_frame"
MARKER_LIFETIME_S = 0.3


def _transform_msg(parent: str, child: str, rot: np.ndarray, pos: np.ndarray, stamp) -> TransformStamped:
    msg = TransformStamped()
    msg.header.stamp = stamp
    msg.header.frame_id = parent
    msg.child_frame_id = child
    msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = (
        float(v) for v in np.asarray(pos, dtype=np.float64).reshape(3)
    )
    qx, qy, qz, qw = Rotation.from_matrix(np.asarray(rot, dtype=np.float64)).as_quat()
    msg.transform.rotation.x = float(qx)
    msg.transform.rotation.y = float(qy)
    msg.transform.rotation.z = float(qz)
    msg.transform.rotation.w = float(qw)
    return msg


def _margin_color(margin: float) -> tuple[float, float, float]:
    """Red at low decision margin, green at >= 60."""
    t = float(np.clip(margin / 60.0, 0.0, 1.0))
    return 1.0 - t, t, 0.0


class AprilTagRvizPublisher(Node):
    def __init__(
        self,
        *,
        base_frame: str = DEFAULT_BASE_FRAME,
        camera_frame: str = DEFAULT_CAMERA_FRAME,
        tag_size_m: float = TAG_SIZE_M,
        publish_image: bool = True,
    ):
        super().__init__("apriltag_rviz_debug")
        self._base_frame = base_frame
        self._camera_frame = camera_frame
        self._tag_size_m = tag_size_m
        self._publish_image = publish_image
        self._tf = TransformBroadcaster(self)
        self._static_tf = StaticTransformBroadcaster(self)
        self._marker_pub = self.create_publisher(MarkerArray, "/apriltag/markers", 10)
        self._image_pub = self.create_publisher(Image, "/apriltag/image_annotated", 2)

        camera_to_base = np.asarray(CAMERA_TO_BASE_4X4_DEFAULT, dtype=np.float64)
        self._static_tf.sendTransform(
            _transform_msg(
                base_frame, camera_frame, camera_to_base[:3, :3], camera_to_base[:3, 3],
                self.get_clock().now().to_msg(),
            )
        )
        self.get_logger().info(
            f"Publishing {base_frame} -> {camera_frame} -> tag_<id>, /apriltag/markers, /apriltag/image_annotated"
        )

    def publish(self, tags: list, frame_bgr: np.ndarray | None = None) -> None:
        """Publish a list of detections (as returned by detect_tags_any_family)."""
        stamp = self.get_clock().now().to_msg()
        lifetime = Duration(sec=0, nanosec=int(MARKER_LIFETIME_S * 1e9))
        markers = MarkerArray()
        ref_tag = find_reference_tag(tags)
        for tag in tags:
            tag_id = tag.tag_id
            family = getattr(tag, "tag_family", TAG_FAMILY)
            pos = tag.pose_t.reshape(3)
            self._tf.sendTransform(_transform_msg(self._camera_frame, tag_frame_name(tag), tag.pose_R, pos, stamp))

            qx, qy, qz, qw = Rotation.from_matrix(tag.pose_R).as_quat()
            r, g, b = _margin_color(tag.decision_margin)

            square = Marker()
            square.header.frame_id = self._camera_frame
            square.header.stamp = stamp
            square.ns = f"tag/{family}"
            square.id = int(tag_id)
            square.type = Marker.CUBE
            square.action = Marker.ADD
            square.pose.position.x, square.pose.position.y, square.pose.position.z = (float(v) for v in pos)
            square.pose.orientation.x, square.pose.orientation.y = float(qx), float(qy)
            square.pose.orientation.z, square.pose.orientation.w = float(qz), float(qw)
            square.scale.x = square.scale.y = self._tag_size_m
            square.scale.z = 0.001
            square.color.r, square.color.g, square.color.b, square.color.a = r, g, b, 0.8
            square.lifetime = lifetime
            markers.markers.append(square)

            label = Marker()
            label.header = square.header
            label.ns = f"label/{family}"
            label.id = int(tag_id)
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position.x, label.pose.position.y = float(pos[0]), float(pos[1]) - 1.5 * self._tag_size_m
            label.pose.position.z = float(pos[2])
            label.pose.orientation.w = 1.0
            label.scale.z = 0.012
            label.color.r = label.color.g = label.color.b = label.color.a = 1.0
            ref = " (ref)" if tag is ref_tag else ""
            label.text = f"{tag_label(tag)}{ref} m={tag.decision_margin:.0f}"
            label.lifetime = lifetime
            markers.markers.append(label)
        self._marker_pub.publish(markers)

        if self._publish_image and frame_bgr is not None:
            self._image_pub.publish(self._annotated_image(tags, frame_bgr, stamp))

    def _annotated_image(self, tags: list, frame_bgr: np.ndarray, stamp) -> Image:
        img = frame_bgr.copy()
        for tag in tags:
            r, g, b = _margin_color(tag.decision_margin)
            color = (int(255 * b), int(255 * g), int(255 * r))
            corners = np.asarray(tag.corners, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [corners], True, color, 2)
            cx, cy = (int(v) for v in tag.center)
            cv2.putText(img, f"{tag_label(tag)} m={tag.decision_margin:.0f}", (cx + 8, cy - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        msg = Image()
        msg.header.stamp = stamp
        msg.header.frame_id = self._camera_frame
        msg.height, msg.width = img.shape[:2]
        msg.encoding = "bgr8"
        msg.is_bigendian = 0
        msg.step = img.shape[1] * 3
        msg.data = img.tobytes()
        return msg


def _rviz_env() -> dict[str, str]:
    """Environment without the Qt overrides that importing opencv-python injects.

    cv2 points QT_QPA_PLATFORM_PLUGIN_PATH / QT_QPA_FONTDIR at its bundled Qt and
    prepends its lib dir to LD_LIBRARY_PATH; rviz2 inherits those and dies with
    'Could not load the Qt platform plugin "xcb"'.
    """
    env = dict(os.environ)
    for key in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
        if "cv2" in env.get(key, ""):
            env.pop(key)
    if "LD_LIBRARY_PATH" in env:
        env["LD_LIBRARY_PATH"] = ":".join(p for p in env["LD_LIBRARY_PATH"].split(":") if "/cv2/" not in p)
    return env


def launch_rviz() -> subprocess.Popen | None:
    rviz = shutil.which("rviz2")
    if rviz is None:
        print("rviz2 not found on PATH; start it manually")
        return None
    return subprocess.Popen([rviz, "-d", str(RVIZ_CONFIG_PATH)], env=_rviz_env())


def init_ros_publisher(**kwargs) -> AprilTagRvizPublisher:
    if not rclpy.ok():
        rclpy.init()
    return AprilTagRvizPublisher(**kwargs)


def shutdown_ros_publisher(node: AprilTagRvizPublisher) -> None:
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
