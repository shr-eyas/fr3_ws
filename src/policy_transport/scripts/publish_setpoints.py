#!/usr/bin/env python3
"""
Publish equilibrium pose setpoints (position + orientation) to:
  /cartesian_impedance_controller/equilibrium_pose   (geometry_msgs/PoseStamped)

Optional twist setpoints to:
  /cartesian_impedance_controller/equilibrium_twist  (geometry_msgs/TwistStamped)

It loads:
  demo.csv
  source_keypoints.csv
  target_keypoints.csv

Then:
  - fits affine + GP residual transport from source_kp -> target_kp
  - transports the demo positions
  - transports orientations via Jacobian pushforward + polar projection
  - (default) applies plane-distance correction + indent to ensure contact on the whiteboard

Run:
  rosrun <your_pkg> publish_setpoints.py
or:
  python3 publish_setpoints.py
"""

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

import rospy
from geometry_msgs.msg import PoseStamped, TwistStamped

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from scipy.linalg import polar


# ----------------------------
# CSV loaders
# ----------------------------

def read_keypoints_csv(path: str) -> np.ndarray:
    df = pd.read_csv(path)
    pts = df[["x", "y", "z"]].to_numpy(dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Keypoints at {path} must be Nx3 (x,y,z). Got {pts.shape}.")
    return pts

def read_demo_csv(path: str):
    df = pd.read_csv(path)
    t = df["ros_time"].to_numpy(dtype=float)
    X = df[["x", "y", "z"]].to_numpy(dtype=float)

    R_cols = ["r11","r12","r13","r21","r22","r23","r31","r32","r33"]
    R_flat = df[R_cols].to_numpy(dtype=float)
    R = R_flat.reshape(-1, 3, 3)
    return t, X, R


# ----------------------------
# Plane utilities (for whiteboard contact)
# ----------------------------

def fit_plane_pca(P: np.ndarray):
    """
    Fit plane to Nx3 points using PCA.
    Returns (p0, n) with ||n||=1, plane equation n·(x - p0)=0.
    """
    p0 = P.mean(axis=0)
    X = P - p0
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    n = Vt[-1, :]
    n = n / (np.linalg.norm(n) + 1e-12)
    return p0, n

def signed_distance_to_plane(X: np.ndarray, p0: np.ndarray, n: np.ndarray) -> np.ndarray:
    return (X - p0) @ n

def enforce_plane_distance(X: np.ndarray, p0: np.ndarray, n: np.ndarray, d_des: np.ndarray) -> np.ndarray:
    """
    Shift each point along n so that signed distance becomes d_des.
    """
    d_cur = signed_distance_to_plane(X, p0, n)
    return X - ((d_cur - d_des)[:, None] * n[None, :])


# ----------------------------
# Rotation / quaternion utilities
# ----------------------------

def quat_from_R(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion [x,y,z,w]."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        S = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S

    q = np.array([x, y, z, w], dtype=float)
    q /= (np.linalg.norm(q) + 1e-12)
    return q

def make_quat_sequence_continuous(Q: np.ndarray) -> np.ndarray:
    """
    Avoid sign flips: ensure consecutive quaternions have positive dot product.
    Q shape: (N,4) [x,y,z,w]
    """
    Qc = Q.copy()
    for i in range(1, len(Qc)):
        if np.dot(Qc[i-1], Qc[i]) < 0.0:
            Qc[i] *= -1.0
    return Qc

def quat_mul(q1, q2):
    """Hamilton product, quaternions in [x,y,z,w]."""
    x1,y1,z1,w1 = q1
    x2,y2,z2,w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    ], dtype=float)

def quat_conj(q):
    x,y,z,w = q
    return np.array([-x,-y,-z,w], dtype=float)

def axis_angle_from_quat(q):
    """q [x,y,z,w] normalized -> (axis, angle)."""
    q = q / (np.linalg.norm(q) + 1e-12)
    x,y,z,w = q
    w = np.clip(w, -1.0, 1.0)
    angle = 2.0 * np.arccos(w)
    s = np.sqrt(max(1.0 - w*w, 0.0))
    if s < 1e-8:
        return np.array([1.0, 0.0, 0.0]), 0.0
    axis = np.array([x, y, z]) / s
    return axis, angle


# ----------------------------
# Affine + GP residual transport
# ----------------------------

@dataclass
class AffineTransform:
    do_scale: bool = False
    do_rotation: bool = True
    scale: float = 1.0
    rotation_matrix: np.ndarray = None
    S_centroid: np.ndarray = None
    T_centroid: np.ndarray = None

    def fit(self, S: np.ndarray, T: np.ndarray):
        assert S.shape == T.shape and S.shape[1] == 3
        self.S_centroid = np.mean(S, axis=0)
        self.T_centroid = np.mean(T, axis=0)
        S0 = S - self.S_centroid
        T0 = T - self.T_centroid

        H = S0.T @ T0
        rank_H = np.linalg.matrix_rank(H)

        # IMPORTANT: for planar keypoints (whiteboard) rank is usually 2.
        # Only give up if it's truly degenerate (<2).
        if (not self.do_rotation) or (rank_H < 2):
            Rm = np.eye(3)
        else:
            U, _, Vt = np.linalg.svd(H)
            V = Vt.T
            Rm = V @ U.T
            if np.linalg.det(Rm) < 0:
                V[:, -1] *= -1
                Rm = V @ U.T

        self.rotation_matrix = Rm

        if self.do_scale:
            S_rot = (Rm @ S0.T).T
            self.scale = float(np.sum(S_rot * T0) / (np.sum(S_rot**2) + 1e-12))
        else:
            self.scale = 1.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        X0 = X - self.S_centroid
        Y0 = (self.scale * (self.rotation_matrix @ X0.T)).T
        return Y0 + self.T_centroid

    def jacobian(self) -> np.ndarray:
        return self.scale * self.rotation_matrix


@dataclass
class TransportMap:
    affine: AffineTransform
    gp: GaussianProcessRegressor

    @staticmethod
    def make_gp(optimizer=None):
        # defaults chosen to be stable; keypoints on a board are usually well-behaved
        kernel = C(1.0) * RBF(length_scale=[0.08, 0.08, 0.08]) + WhiteKernel(noise_level=1e-4)
        return GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-8,
            normalize_y=True,
            optimizer=optimizer,
            n_restarts_optimizer=3
        )

    @classmethod
    def fit_from_keypoints(cls, source_kp, target_kp, gp_opt=None):
        affine = AffineTransform(do_scale=False, do_rotation=True)
        affine.fit(source_kp, target_kp)

        Xk = affine.predict(source_kp)
        Yk = target_kp - Xk

        gp = cls.make_gp(optimizer=gp_opt)
        gp.fit(Xk, Yk)
        return cls(affine=affine, gp=gp)

    def transport_positions(self, X):
        X_aff = self.affine.predict(X)
        return X_aff + self.gp.predict(X_aff)

    def jacobian(self, X):
        """
        Finite-diff Jacobian:
          phi(x) = gamma(x) + psi(gamma(x))
          J_phi = J_g + J_psi(gamma(x)) * J_g
        """
        eps = 1e-4
        X_aff = self.affine.predict(X)
        Jg = self.affine.jacobian()

        Jpsi_all = np.zeros((X.shape[0], 3, 3))
        for k in range(3):
            d = np.zeros(3); d[k] = eps
            plus = self.gp.predict(X_aff + d)
            minus = self.gp.predict(X_aff - d)
            Jpsi_all[:, :, k] = (plus - minus) / (2 * eps)

        Jphi = np.zeros_like(Jpsi_all)
        for i in range(X.shape[0]):
            Jphi[i] = Jg + (Jpsi_all[i] @ Jg)
        return Jphi

    def transport_orientations(self, X, R):
        """
        Orientation pushforward:
          M = J_phi(x) @ R
          R_hat = closest proper rotation to M (polar decomposition)
        """
        J = self.jacobian(X)
        R_hat = np.zeros_like(R)
        for i in range(X.shape[0]):
            M = J[i] @ R[i]
            U, _ = polar(M)
            if np.linalg.det(U) < 0:
                U[:, -1] *= -1
            R_hat[i] = U
        return R_hat


# ----------------------------
# Optional: compute twist series from pose sequence
# ----------------------------

def compute_twist_series(t, X, R):
    """
    Approx desired twist in base frame:
      v = dx/dt
      omega from q_delta = q_{i+1} * inv(q_i)
    Returns Nx6, last repeats previous.
    """
    N = len(t)
    twist = np.zeros((N, 6), dtype=float)
    Q = np.array([quat_from_R(R[i]) for i in range(N)], dtype=float)
    Q = make_quat_sequence_continuous(Q)

    for i in range(N - 1):
        dt = float(t[i+1] - t[i])
        if dt <= 1e-6:
            dt = 1e-3

        v = (X[i+1] - X[i]) / dt

        q_delta = quat_mul(Q[i+1], quat_conj(Q[i]))
        q_delta /= (np.linalg.norm(q_delta) + 1e-12)
        axis, angle = axis_angle_from_quat(q_delta)
        omega = axis * (angle / dt)

        twist[i, 0:3] = v
        twist[i, 3:6] = omega

    twist[-1] = twist[-2]
    return twist


# ----------------------------
# Main ROS node
# ----------------------------

def main():
    ap = argparse.ArgumentParser()

    # Defaults: your paths
    ap.add_argument("--demo", default="/home/sophia/fr3_ws/src/policy_transport/data/demo.csv")
    ap.add_argument("--source_kp", default="/home/sophia/fr3_ws/src/policy_transport/data/source_keypoints.csv")
    ap.add_argument("--target_kp", default="/home/sophia/fr3_ws/src/policy_transport/data/target_keypoints.csv")

    # Defaults: typical controller topics
    ap.add_argument("--pose_topic", default="/cartesian_impedance_controller/equilibrium_pose")
    ap.add_argument("--twist_topic", default="/cartesian_impedance_controller/equilibrium_twist")

    ap.add_argument("--mode", choices=["source", "transported"], default="transported",
                    help="Publish original demo setpoints or transported setpoints.")
    ap.add_argument("--publish_twist", action="store_true",
                    help="Also publish TwistStamped (usually not required for pure pose playback).")

    ap.add_argument("--stride", type=int, default=1,
                    help="Downsample factor: 5 = publish every 5th row.")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="Playback speed multiplier. 2.0 = twice as fast, 0.5 = half speed.")

    ap.add_argument("--frame_id", default="world",
                    help="PoseStamped header.frame_id (controller ignores it, but RViz likes it).")

    # Default ON: plane correction + indent to ensure board contact
    ap.add_argument("--plane_correct", action="store_true", default=True,
                    help="(default ON) Match demo signed distance to board plane and apply indent.")
    ap.add_argument("--no_plane_correct", action="store_true",
                    help="Disable plane correction.")

    # Default indent: 8cm into the board
    ap.add_argument("--indent", type=float, default=0.08,
                    help="Extra penetration into the board along target plane normal (meters). Default 0.08.")

    # GP optimizer off by default (stable)
    ap.add_argument("--optimize_kernel", action="store_true",
                    help="Enable GP hyperparameter optimization.")
    args = ap.parse_args()

    if args.no_plane_correct:
        args.plane_correct = False

    # Load data
    t, X_demo, R_demo = read_demo_csv(args.demo)
    source_kp = read_keypoints_csv(args.source_kp)
    target_kp = read_keypoints_csv(args.target_kp)

    stride = max(1, args.stride)
    t = t[::stride]
    X_demo = X_demo[::stride]
    R_demo = R_demo[::stride]

    # Build setpoints
    if args.mode == "transported":
        gp_opt = "fmin_l_bfgs_b" if args.optimize_kernel else None
        transport = TransportMap.fit_from_keypoints(source_kp, target_kp, gp_opt=gp_opt)

        X_pub = transport.transport_positions(X_demo)
        R_pub = transport.transport_orientations(X_demo, R_demo)

        # sanity check
        kp_mapped = transport.transport_positions(source_kp)
        kp_err = np.linalg.norm(kp_mapped - target_kp, axis=1)
        print(f"[check] keypoint transport errors (m): {kp_err} | mean={kp_err.mean():.9e}")

        # --- Plane correction for the whiteboard ---
        if args.plane_correct:
            pS, nS = fit_plane_pca(source_kp)
            pT, nT = fit_plane_pca(target_kp)

            # Choose nS sign so that the demo lies mostly on + side (median distance >= 0)
            dS = signed_distance_to_plane(X_demo, pS, nS)
            if np.median(dS) < 0:
                nS = -nS
                dS = signed_distance_to_plane(X_demo, pS, nS)

            # Align target normal with source normal
            if np.dot(nS, nT) < 0:
                nT = -nT

            # Desired target signed distances: match demo, then "push in" by indent
            d_des = dS - args.indent

            X_pub = enforce_plane_distance(X_pub, pT, nT, d_des)

            rospy.loginfo(f"[plane] enabled. indent={args.indent:.4f} m. "
                          f"demo dS median={np.median(dS):.4f}, min={np.min(dS):.4f}, max={np.max(dS):.4f}")

    else:
        X_pub = X_demo
        R_pub = R_demo

    # quaternions for publishing + continuity
    Q_pub = np.array([quat_from_R(R_pub[i]) for i in range(len(R_pub))], dtype=float)
    Q_pub = make_quat_sequence_continuous(Q_pub)

    # Optional twist
    if args.publish_twist:
        twist_series = compute_twist_series(t, X_pub, R_pub)

    # ROS init and publishers
    rospy.init_node("equilibrium_setpoint_player", anonymous=True)
    pub_pose = rospy.Publisher(args.pose_topic, PoseStamped, queue_size=1)
    pub_twist = rospy.Publisher(args.twist_topic, TwistStamped, queue_size=1) if args.publish_twist else None

    rospy.loginfo(f"Publishing poses to:  {args.pose_topic}")
    if args.publish_twist:
        rospy.loginfo(f"Publishing twists to: {args.twist_topic}")
    rospy.loginfo(f"Mode={args.mode}, stride={stride}, speed={args.speed}, plane_correct={args.plane_correct}, indent={args.indent:.4f}")

    # Playback: sleep based on demo dt, but clamp to avoid silly rates
    dt_min = 0.002   # 500 Hz max
    dt_max = 0.05    # 20 Hz min

    for i in range(len(t)):
        if rospy.is_shutdown():
            break

        msg = PoseStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = args.frame_id

        msg.pose.position.x = float(X_pub[i, 0])
        msg.pose.position.y = float(X_pub[i, 1])
        msg.pose.position.z = float(X_pub[i, 2])

        msg.pose.orientation.x = float(Q_pub[i, 0])
        msg.pose.orientation.y = float(Q_pub[i, 1])
        msg.pose.orientation.z = float(Q_pub[i, 2])
        msg.pose.orientation.w = float(Q_pub[i, 3])

        pub_pose.publish(msg)

        if args.publish_twist:
            tw = TwistStamped()
            tw.header.stamp = msg.header.stamp
            tw.header.frame_id = args.frame_id
            tw.twist.linear.x  = float(twist_series[i, 0])
            tw.twist.linear.y  = float(twist_series[i, 1])
            tw.twist.linear.z  = float(twist_series[i, 2])
            tw.twist.angular.x = float(twist_series[i, 3])
            tw.twist.angular.y = float(twist_series[i, 4])
            tw.twist.angular.z = float(twist_series[i, 5])
            pub_twist.publish(tw)

        if i < len(t) - 1:
            dt = float(t[i+1] - t[i])
            if not np.isfinite(dt) or dt <= 0.0:
                dt = dt_min
            dt = dt / max(args.speed, 1e-6)
            dt = float(np.clip(dt, dt_min, dt_max))
            rospy.sleep(dt)

    rospy.loginfo("Done publishing trajectory setpoints.")


if __name__ == "__main__":
    main()




# #!/usr/bin/env python3
# import argparse
# from dataclasses import dataclass

# import numpy as np
# import pandas as pd

# import rospy
# from geometry_msgs.msg import PoseStamped, TwistStamped

# from sklearn.gaussian_process import GaussianProcessRegressor
# from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
# from scipy.linalg import polar


# # ----------------------------
# # CSV loaders
# # ----------------------------

# def read_keypoints_csv(path: str) -> np.ndarray:
#     df = pd.read_csv(path)
#     pts = df[["x", "y", "z"]].to_numpy(dtype=float)
#     if pts.ndim != 2 or pts.shape[1] != 3:
#         raise ValueError(f"Keypoints at {path} must be Nx3 (x,y,z). Got {pts.shape}.")
#     return pts

# def read_demo_csv(path: str):
#     df = pd.read_csv(path)
#     t = df["ros_time"].to_numpy(dtype=float)
#     X = df[["x", "y", "z"]].to_numpy(dtype=float)
#     R_cols = ["r11","r12","r13","r21","r22","r23","r31","r32","r33"]
#     R_flat = df[R_cols].to_numpy(dtype=float)
#     R = R_flat.reshape(-1, 3, 3)
#     return t, X, R


# # ----------------------------
# # Rotation conversions
# # ----------------------------

# def quat_from_R(R: np.ndarray) -> np.ndarray:
#     """
#     Convert rotation matrix to quaternion [x,y,z,w].
#     """
#     # Robust-ish branchy conversion
#     tr = R[0, 0] + R[1, 1] + R[2, 2]
#     if tr > 0.0:
#         S = np.sqrt(tr + 1.0) * 2.0
#         w = 0.25 * S
#         x = (R[2, 1] - R[1, 2]) / S
#         y = (R[0, 2] - R[2, 0]) / S
#         z = (R[1, 0] - R[0, 1]) / S
#     elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
#         S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
#         w = (R[2, 1] - R[1, 2]) / S
#         x = 0.25 * S
#         y = (R[0, 1] + R[1, 0]) / S
#         z = (R[0, 2] + R[2, 0]) / S
#     elif R[1, 1] > R[2, 2]:
#         S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
#         w = (R[0, 2] - R[2, 0]) / S
#         x = (R[0, 1] + R[1, 0]) / S
#         y = 0.25 * S
#         z = (R[1, 2] + R[2, 1]) / S
#     else:
#         S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
#         w = (R[1, 0] - R[0, 1]) / S
#         x = (R[0, 2] + R[2, 0]) / S
#         y = (R[1, 2] + R[2, 1]) / S
#         z = 0.25 * S

#     q = np.array([x, y, z, w], dtype=float)
#     q /= (np.linalg.norm(q) + 1e-12)
#     return q

# def quat_mul(q1, q2):
#     """
#     Hamilton product, quaternions in [x,y,z,w]
#     """
#     x1,y1,z1,w1 = q1
#     x2,y2,z2,w2 = q2
#     return np.array([
#         w1*x2 + x1*w2 + y1*z2 - z1*y2,
#         w1*y2 - x1*z2 + y1*w2 + z1*x2,
#         w1*z2 + x1*y2 - y1*x2 + z1*w2,
#         w1*w2 - x1*x2 - y1*y2 - z1*z2
#     ], dtype=float)

# def quat_conj(q):
#     x,y,z,w = q
#     return np.array([-x,-y,-z,w], dtype=float)

# def axis_angle_from_quat(q):
#     """
#     q in [x,y,z,w], assumed normalized.
#     Returns axis (3,), angle (scalar in [0,pi]).
#     """
#     q = q / (np.linalg.norm(q) + 1e-12)
#     x,y,z,w = q
#     w = np.clip(w, -1.0, 1.0)
#     angle = 2.0 * np.arccos(w)
#     s = np.sqrt(max(1.0 - w*w, 0.0))
#     if s < 1e-8:
#         return np.array([1.0, 0.0, 0.0]), 0.0
#     axis = np.array([x, y, z]) / s
#     return axis, angle


# # ----------------------------
# # Affine + GP residual transport
# # ----------------------------

# @dataclass
# class AffineTransform:
#     do_scale: bool = True
#     do_rotation: bool = True
#     scale: float = 1.0
#     rotation_matrix: np.ndarray = None
#     S_centroid: np.ndarray = None
#     T_centroid: np.ndarray = None

#     def fit(self, S: np.ndarray, T: np.ndarray):
#         assert S.shape == T.shape and S.shape[1] == 3
#         self.S_centroid = np.mean(S, axis=0)
#         self.T_centroid = np.mean(T, axis=0)
#         S0 = S - self.S_centroid
#         T0 = T - self.T_centroid

#         H = S0.T @ T0
#         rank_H = np.linalg.matrix_rank(H)

#         if (not self.do_rotation) or (rank_H < 3):
#             Rm = np.eye(3)
#         else:
#             U, _, Vt = np.linalg.svd(H)
#             V = Vt.T
#             Rm = V @ U.T
#             if np.linalg.det(Rm) < 0:
#                 V[:, -1] *= -1
#                 Rm = V @ U.T
#         self.rotation_matrix = Rm

#         if self.do_scale:
#             S_rot = (Rm @ S0.T).T
#             self.scale = float(np.sum(S_rot * T0) / (np.sum(S_rot**2) + 1e-12))
#         else:
#             self.scale = 1.0

#     def predict(self, X: np.ndarray) -> np.ndarray:
#         X0 = X - self.S_centroid
#         Y0 = (self.scale * (self.rotation_matrix @ X0.T)).T
#         return Y0 + self.T_centroid

#     def jacobian(self) -> np.ndarray:
#         return self.scale * self.rotation_matrix


# @dataclass
# class TransportMap:
#     affine: AffineTransform
#     gp: GaussianProcessRegressor

#     @staticmethod
#     def make_gp(optimizer=None):
#         kernel = C(1.0) * RBF(length_scale=[0.5, 0.5, 0.5]) + WhiteKernel(noise_level=1e-6)
#         return GaussianProcessRegressor(kernel=kernel, alpha=1e-6,
#                                         optimizer=optimizer, n_restarts_optimizer=5)

#     @classmethod
#     def fit_from_keypoints(cls, source_kp, target_kp, gp_opt=None):
#         affine = AffineTransform(do_scale=True, do_rotation=True)
#         affine.fit(source_kp, target_kp)

#         Xk = affine.predict(source_kp)        # GP inputs
#         Yk = target_kp - Xk                   # residual outputs

#         gp = cls.make_gp(optimizer=gp_opt)
#         gp.fit(Xk, Yk)
#         return cls(affine=affine, gp=gp)

#     def transport_positions(self, X):
#         X_aff = self.affine.predict(X)
#         return X_aff + self.gp.predict(X_aff)

#     def jacobian(self, X):
#         """
#         Finite-diff Jacobian:
#           phi(x) = gamma(x) + psi(gamma(x))
#           J_phi = J_g + J_psi(gamma(x)) * J_g
#         """
#         eps = 1e-4
#         X_aff = self.affine.predict(X)
#         Jg = self.affine.jacobian()

#         Jpsi_all = np.zeros((X.shape[0], 3, 3))
#         for k in range(3):
#             d = np.zeros(3); d[k] = eps
#             plus = self.gp.predict(X_aff + d)
#             minus = self.gp.predict(X_aff - d)
#             Jpsi_all[:, :, k] = (plus - minus) / (2 * eps)

#         Jphi = np.zeros_like(Jpsi_all)
#         for i in range(X.shape[0]):
#             Jphi[i] = Jg + (Jpsi_all[i] @ Jg)
#         return Jphi

#     def transport_orientations(self, X, R):
#         """
#         Orientation pushforward:
#           M = J_phi(x) @ R
#           R_hat = closest proper rotation to M via polar decomposition
#         """
#         J = self.jacobian(X)
#         R_hat = np.zeros_like(R)
#         for i in range(X.shape[0]):
#             M = J[i] @ R[i]
#             U, _ = polar(M)
#             if np.linalg.det(U) < 0:
#                 U[:, -1] *= -1
#             R_hat[i] = U
#         return R_hat


# # ----------------------------
# # Trajectory -> Twist (optional)
# # ----------------------------

# def compute_twist_series(t, X, R):
#     """
#     Compute desired twist in base frame (approx):
#       v = (x_{i+1} - x_i)/dt
#       omega from q_delta = q_{i+1} * inv(q_i)  (world-fixed / base frame)
#     Returns twist Nx6 aligned with samples (last sample repeats previous).
#     """
#     N = len(t)
#     twist = np.zeros((N, 6), dtype=float)

#     q = np.array([quat_from_R(R[i]) for i in range(N)])

#     for i in range(N - 1):
#         dt = float(t[i+1] - t[i])
#         if dt <= 1e-6:
#             dt = 1e-3

#         v = (X[i+1] - X[i]) / dt

#         # base/world-fixed delta
#         q_delta = quat_mul(q[i+1], quat_conj(q[i]))
#         q_delta /= (np.linalg.norm(q_delta) + 1e-12)
#         axis, angle = axis_angle_from_quat(q_delta)
#         omega = axis * (angle / dt)

#         twist[i, 0:3] = v
#         twist[i, 3:6] = omega

#     twist[-1] = twist[-2]
#     return twist


# # ----------------------------
# # ROS publisher
# # ----------------------------

# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--demo", default="/home/sophia/fr3_ws/src/policy_transport/data/demo.csv")
#     ap.add_argument("--source_kp", default="/home/sophia/fr3_ws/src/policy_transport/data/source_keypoints.csv")
#     ap.add_argument("--target_kp", default="/home/sophia/fr3_ws/src/policy_transport/data/target_keypoints.csv")

#     ap.add_argument("--pose_topic", default="/cartesian_impedance_controller/equilibrium_pose")
#     ap.add_argument("--twist_topic", default="/cartesian_impedance_controller/equilibrium_twist")

#     ap.add_argument("--mode", choices=["source", "transported"], default="transported",
#                     help="Publish original demo setpoints or transported setpoints.")
#     ap.add_argument("--publish_twist", action="store_true",
#                     help="Also publish TwistStamped to equilibrium_twist.")

#     ap.add_argument("--stride", type=int, default=1,
#                     help="Downsample factor: 5 = publish every 5th row.")
#     ap.add_argument("--speed", type=float, default=1.0,
#                     help="Playback speed multiplier. 2.0 = twice as fast, 0.5 = half speed.")
#     ap.add_argument("--optimize_kernel", action="store_true",
#                     help="Enable GP hyperparameter optimization (can be unstable with 4 keypoints).")

#     ap.add_argument("--frame_id", default="world",
#                     help="PoseStamped header.frame_id (controller ignores it, but nice for RViz).")
#     args = ap.parse_args()

#     # Load
#     t, X, R = read_demo_csv(args.demo)
#     source_kp = read_keypoints_csv(args.source_kp)
#     target_kp = read_keypoints_csv(args.target_kp)

#     stride = max(1, args.stride)
#     t = t[::stride]
#     X = X[::stride]
#     R = R[::stride]

#     # Transport if requested
#     if args.mode == "transported":
#         gp_opt = None 
#         transport = TransportMap.fit_from_keypoints(source_kp, target_kp, gp_opt=gp_opt)

#         X_pub = transport.transport_positions(X)
#         R_pub = transport.transport_orientations(X, R)

#         # sanity check
#         kp_mapped = transport.transport_positions(source_kp)
#         kp_err = np.linalg.norm(kp_mapped - target_kp, axis=1)
#         rospy.loginfo(f"[check] keypoint transport errors (m): {kp_err} | mean={kp_err.mean():.9e}")
#     else:
#         X_pub = X
#         R_pub = R

#     # Desired twist (optional)
#     if args.publish_twist:
#         twist_series = compute_twist_series(t, X_pub, R_pub)

#     # ROS init
#     rospy.init_node("equilibrium_setpoint_player", anonymous=True)
#     pub_pose = rospy.Publisher(args.pose_topic, PoseStamped, queue_size=1)
#     pub_twist = rospy.Publisher(args.twist_topic, TwistStamped, queue_size=1) if args.publish_twist else None

#     rospy.loginfo(f"Publishing poses to:  {args.pose_topic}")
#     if args.publish_twist:
#         rospy.loginfo(f"Publishing twists to: {args.twist_topic}")
#     rospy.loginfo(f"Mode: {args.mode}, stride: {stride}, speed: {args.speed}")

#     # Playback respecting demo timing (scaled by --speed)
#     # If your controller is filtering, it’s usually fine to run at the demo’s native dt.
#     for i in range(len(t)):
#         if rospy.is_shutdown():
#             break

#         msg = PoseStamped()
#         msg.header.stamp = rospy.Time.now()
#         msg.header.frame_id = args.frame_id

#         msg.pose.position.x = float(X_pub[i, 0])
#         msg.pose.position.y = float(X_pub[i, 1])
#         msg.pose.position.z = float(X_pub[i, 2])

#         q = quat_from_R(R_pub[i])
#         msg.pose.orientation.x = float(q[0])
#         msg.pose.orientation.y = float(q[1])
#         msg.pose.orientation.z = float(q[2])
#         msg.pose.orientation.w = float(q[3])

#         pub_pose.publish(msg)

#         if args.publish_twist:
#             tw = TwistStamped()
#             tw.header.stamp = msg.header.stamp
#             tw.header.frame_id = args.frame_id
#             tw.twist.linear.x  = float(twist_series[i, 0])
#             tw.twist.linear.y  = float(twist_series[i, 1])
#             tw.twist.linear.z  = float(twist_series[i, 2])
#             tw.twist.angular.x = float(twist_series[i, 3])
#             tw.twist.angular.y = float(twist_series[i, 4])
#             tw.twist.angular.z = float(twist_series[i, 5])
#             pub_twist.publish(tw)

#         # sleep according to original timestamps
#         if i < len(t) - 1:
#             dt = float(t[i+1] - t[i])
#             if dt <= 0.0:
#                 dt = 0.001
#             dt /= max(args.speed, 1e-6)
#             rospy.sleep(dt)

#     rospy.loginfo("Done publishing trajectory setpoints.")


# if __name__ == "__main__":
#     main()
