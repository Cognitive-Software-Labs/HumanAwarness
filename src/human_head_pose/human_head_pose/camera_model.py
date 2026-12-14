"""Camera model: pixel -> unit ray in the camera optical frame (+x right,
+y down, +z forward), for any lens a ROS2 camera driver can describe.

Built from one of, in the order the nodes prefer them
(`camera_info_source.CameraModelSource`):

- a `sensor_msgs/CameraInfo` (`intrinsics_from_camera_info`): K plus the
  lens distortion D for `distortion_model` "plumb_bob" / "rational_polynomial"
  (OpenCV's standard model, undone with `cv2.undistortPointsIter`) or
  "equidistant" (the fisheye model of `cv2.fisheye`, inverted here directly -
  see `_equidistant_rays`);
- a calibration YAML in the `camera_calibration_parsers` format that
  `cameracalibrator` writes and `camera_info_manager` reads
  (`load_camera_info_yaml`), for offline use or a driver without camera_info;
- `camera_hfov_deg` + image size (`intrinsics_from_hfov`): an undistorted
  pinhole with square pixels and the principal point at the image centre -
  the fallback, and the project's only model before camera_info support.

Why it matters (requirement AW-11, docs/context/gaze.md): a pinhole model on
a wide or fisheye lens puts an off-centre person's viewing ray at the wrong
angle - ~20 deg off halfway to the edge of a 146 deg lens - and every
"facing the robot" angle, bearing and distance below is built on that ray.

Rays come from `CameraIntrinsics.rays`, sizes and depths from
`CameraIntrinsics.normalized` (the undistorted point on the z = 1 plane); with
no distortion each is the plain pinhole formula it replaced. A fisheye pixel
90 deg or more off-axis (the corners of a wide lens) has a valid ray but no
point on the z = 1 plane: `normalized` returns NaN for it.
"""

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

PINHOLE = "none"
STANDARD = "plumb_bob"  # also covers "rational_polynomial": same OpenCV model, more coefficients
EQUIDISTANT = "equidistant"

_MODEL_ALIASES = {
    "": PINHOLE,
    "none": PINHOLE,
    "plumb_bob": STANDARD,
    "rational_polynomial": STANDARD,
    "equidistant": EQUIDISTANT,
    "fisheye": EQUIDISTANT,
    "kannala_brandt": EQUIDISTANT,
}

# Iterative undistortion, run to convergence rather than OpenCV's default
# 5 iterations, which leave visible error at the edge of strongly distorted
# lenses.
_UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)


@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_model: str = PINHOLE  # PINHOLE | STANDARD | EQUIDISTANT (see _MODEL_ALIASES)
    distortion: tuple[float, ...] = ()
    skew: float = 0.0  # K[0][1]; ~always 0
    width: int | None = None  # image size the values above are for; None = any
    height: int | None = None
    source: str = "camera_hfov_deg"  # where the model came from, for logs

    @property
    def has_distortion(self) -> bool:
        # Equidistant with all-zero coefficients is still r = f * theta, not a pinhole.
        if self.distortion_model == EQUIDISTANT:
            return True
        return self.distortion_model == STANDARD and any(c != 0.0 for c in self.distortion)

    def camera_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, self.skew, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64
        )

    def _distorted_normalized(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """K^-1 applied to pixels: still distorted, lens model not undone."""
        yd = (pts[:, 1] - self.cy) / self.fy
        xd = (pts[:, 0] - self.cx - self.skew * yd) / self.fx
        return xd, yd

    def _equidistant_rays(self, pts: np.ndarray) -> np.ndarray:
        """Inverts theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 +
        k4 theta^8), theta_d = |K^-1 pixel| (OpenCV's fisheye model) by Newton's
        method, like `cv2.fisheye.undistortPoints` - which clamps theta at
        90 deg, so a wide lens' corners would come back on the wrong ray."""
        k = (list(self.distortion)[:4] + [0.0] * 4)[:4]
        xd, yd = self._distorted_normalized(pts)
        theta_d = np.hypot(xd, yd)
        theta = theta_d.copy()
        for _ in range(50):
            t2 = theta * theta
            f = theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])))) - theta_d
            df = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])))
            step = f / df
            theta = np.clip(theta - step, 0.0, math.pi)
            if np.all(np.abs(step) < 1e-14):
                break
        with np.errstate(invalid="ignore", divide="ignore"):
            scale = np.where(theta_d > 0.0, np.sin(theta) / theta_d, 1.0)
        return np.column_stack((xd * scale, yd * scale, np.cos(theta)))

    def rays(self, pixels) -> np.ndarray:
        """(N, 2) pixels -> (N, 3) unit rays in the camera optical frame."""
        pts = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        if self.distortion_model == EQUIDISTANT:
            return self._equidistant_rays(pts)
        xy = self.normalized_points(pts)
        vec = np.column_stack((xy, np.ones(len(xy))))
        return vec / np.linalg.norm(vec, axis=1, keepdims=True)

    def normalized_points(self, pixels) -> np.ndarray:
        """(N, 2) pixels -> (N, 2) undistorted points on the z = 1 plane, i.e.
        (X/Z, Y/Z) of a point anywhere on each pixel's viewing ray; NaN for a
        ray 90 deg or more off-axis (fisheye only)."""
        pts = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        if not self.has_distortion and self.skew == 0.0:
            return np.column_stack(((pts[:, 0] - self.cx) / self.fx, (pts[:, 1] - self.cy) / self.fy))
        if self.distortion_model == EQUIDISTANT:
            rays = self._equidistant_rays(pts)
            z = np.where(rays[:, 2] > 1e-9, rays[:, 2], np.nan)
            return rays[:, :2] / z[:, None]
        d = np.asarray(self.distortion if self.has_distortion else (), dtype=np.float64)
        out = cv2.undistortPointsIter(pts.reshape(-1, 1, 2), self.camera_matrix(), d, None, None, _UNDISTORT_CRITERIA)
        return out.reshape(-1, 2)

    def project(self, rays) -> np.ndarray:
        """(N, 3) directions in the optical frame -> (N, 2) pixels; the inverse
        of `rays`. NaN where a direction can't be imaged: behind the camera
        for pinhole / plumb_bob, at or past 180 deg off-axis for fisheye."""
        r = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
        out = np.full((len(r), 2), np.nan)
        if self.distortion_model == EQUIDISTANT:
            k = (list(self.distortion)[:4] + [0.0] * 4)[:4]
            rho = np.hypot(r[:, 0], r[:, 1])
            theta = np.arctan2(rho, r[:, 2])
            t2 = theta * theta
            theta_d = theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))
            with np.errstate(invalid="ignore", divide="ignore"):
                scale = np.where(rho > 1e-12, theta_d / rho, 1.0 / np.maximum(r[:, 2], 1e-12))
            ok = theta < math.pi - 1e-6
            xd, yd = r[:, 0] * scale, r[:, 1] * scale
        else:
            ok = r[:, 2] > 1e-9
            z = np.where(ok, r[:, 2], 1.0)
            x, y = r[:, 0] / z, r[:, 1] / z
            if self.has_distortion:
                d = list(self.distortion) + [0.0] * 8
                k1, k2, p1, p2, k3 = d[:5]
                k4, k5, k6 = d[5:8]
                r2 = x * x + y * y
                radial = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
                xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
                yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
            else:
                xd, yd = x, y
        u = self.fx * xd + self.skew * yd + self.cx
        v = self.fy * yd + self.cy
        out[ok] = np.column_stack((u, v))[ok]
        return out

    def normalized(self, u: float, v: float) -> tuple[float, float]:
        x, y = self.normalized_points([(u, v)])[0]
        return float(x), float(y)

    def scaled_to(self, width: int, height: int) -> "CameraIntrinsics":
        """The same lens at another image size (a resized or binned stream).
        Distortion is defined on normalized coordinates, so only K scales."""
        if self.width is None or self.height is None or (self.width, self.height) == (width, height):
            return self
        sx, sy = width / self.width, height / self.height
        return replace(
            self,
            fx=self.fx * sx, fy=self.fy * sy, cx=self.cx * sx, cy=self.cy * sy, skew=self.skew * sx,
            width=width, height=height,
        )

    def describe(self) -> str:
        size = f" for {self.width}x{self.height}" if self.width is not None else ""
        if self.has_distortion:
            lens = f"{self.distortion_model} D={[round(c, 5) for c in self.distortion]}"
        else:
            lens = "pinhole, no distortion"
        return f"{lens}, fx={self.fx:.1f} fy={self.fy:.1f} cx={self.cx:.1f} cy={self.cy:.1f}{size} (from {self.source})"


def intrinsics_from_hfov(image_width: float, image_height: float, hfov_deg: float) -> CameraIntrinsics:
    """Square-pixel assumption (fx == fy) - reasonable for any normal
    camera/phone sensor, and the only option without a real calibration.
    Only right for an undistorted (or rectified) image."""
    fx = (image_width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return CameraIntrinsics(fx=fx, fy=fx, cx=image_width / 2.0, cy=image_height / 2.0)


def _from_k_d(k, d, distortion_model: str, p, width: int, height: int, image_is_rectified: bool, source: str):
    k = [float(v) for v in k]
    model = _MODEL_ALIASES.get((distortion_model or "").strip().lower())
    if model is None:
        raise ValueError(
            f"unsupported distortion_model '{distortion_model}' (supported: plumb_bob, rational_polynomial, "
            "equidistant)"
        )
    if image_is_rectified:
        # A rectified image's own pinhole camera is P's left 3x3, distortion
        # already removed. P all zero = no rectification calibration: K is it.
        p = [float(v) for v in (p if p is not None else [])]
        if len(p) == 12 and p[0] > 0.0 and p[5] > 0.0:
            k = [p[0], p[1], p[2], p[4], p[5], p[6], 0.0, 0.0, 1.0]
        model, d = PINHOLE, ()
    if len(k) != 9 or k[0] <= 0.0 or k[4] <= 0.0:
        raise ValueError("camera matrix K has no focal length (uncalibrated camera?)")
    distortion = tuple(float(c) for c in d) if model != PINHOLE else ()
    return CameraIntrinsics(
        fx=k[0], fy=k[4], cx=k[2], cy=k[5], distortion_model=model, distortion=distortion, skew=k[1],
        width=int(width) if width else None, height=int(height) if height else None, source=source,
    )


def intrinsics_from_camera_info(msg, image_is_rectified: bool = False, source: str = "camera_info") -> CameraIntrinsics:
    """From a `sensor_msgs/CameraInfo` (or anything with its `k`, `d`,
    `distortion_model`, `p`, `width`, `height` fields).

    camera_info describes the RAW image. `image_is_rectified=True` is for a
    node reading the rectified stream instead (image_proc's `image_rect`):
    then the model is P's pinhole with no distortion. Raises ValueError for
    an all-zero K (drivers publish one for an uncalibrated camera) or an
    unsupported distortion model."""
    return _from_k_d(
        msg.k, msg.d, msg.distortion_model, msg.p, msg.width, msg.height, image_is_rectified, source
    )


def load_camera_info_yaml(path: str, image_is_rectified: bool = False) -> CameraIntrinsics:
    """A calibration file in the `camera_calibration_parsers` YAML format
    (`image_width`, `image_height`, `camera_matrix.data`, `distortion_model`,
    `distortion_coefficients.data`, `projection_matrix.data`) - what ROS'
    `cameracalibrator` saves and `camera_info_manager` loads."""
    import yaml

    with open(path) as f:
        calib = yaml.safe_load(f)

    def data(key):
        entry = calib.get(key)
        return entry.get("data") if isinstance(entry, dict) else entry

    return _from_k_d(
        data("camera_matrix") or [],
        data("distortion_coefficients") or [],
        calib.get("distortion_model", "plumb_bob"),
        data("projection_matrix"),
        calib.get("image_width"),
        calib.get("image_height"),
        image_is_rectified,
        source=f"file {path}",
    )


def pixel_ray_camera_frame(u: float, v: float, intrinsics: CameraIntrinsics) -> np.ndarray:
    """Unit 3D ray from the camera's optical center through pixel (u, v),
    camera optical frame (+x right, +y down, +z forward)."""
    if intrinsics.distortion_model == EQUIDISTANT:
        return intrinsics.rays([(u, v)])[0]
    x, y = intrinsics.normalized(u, v)
    vec = np.array([x, y, 1.0], dtype=np.float64)
    return vec / np.linalg.norm(vec)


def bearing_deg_at(u: float, v: float, intrinsics: CameraIntrinsics) -> float:
    """Azimuth of pixel (u, v)'s viewing ray from the optical axis (0 = dead
    ahead, positive = right): `human_head_pose.geometry.bearing_deg` for any
    lens. With no distortion it doesn't depend on `v`."""
    ray = pixel_ray_camera_frame(u, v, intrinsics)
    return math.degrees(math.atan2(ray[0], ray[2]))
