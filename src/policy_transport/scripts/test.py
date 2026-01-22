#!/usr/bin/env python3
"""
Visualize a demo trajectory (position + full orientation axes) and its transported version
using an Affine + GP residual transportation map.

- Left plot: original demo in source space
- Right plot: transported demo in target space
- Both plots: show source + target keypoints

Orientation visualization:
- Draws the EE frame as 3 axis line segments (x,y,z axes) anchored at the EE position.
- By default, axis length = 0.06 m (adjust with --axis_len)

Orientation transport:
- Uses Jacobian transport: M = J_phi(x) @ R, then projects to nearest proper rotation via polar decomposition.

Run:
  python3 visualize_transport.py

Options:
  python3 visualize_transport.py --stride 5
  python3 visualize_transport.py --axis_len 0.08
  python3 visualize_transport.py --optimize_kernel
  python3 visualize_transport.py --save_mp4 out.mp4
"""

import argparse
from dataclasses import dataclass
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers "3d" projection)
from matplotlib.animation import FuncAnimation

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from scipy.linalg import polar


# ----------------------------
# IO
# ----------------------------

def read_keypoints_csv(path: str) -> np.ndarray:
    df = pd.read_csv(path)
    pts = df[["x", "y", "z"]].to_numpy(dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Keypoints at {path} must be Nx3 (x,y,z). Got {pts.shape}.")
    return pts

def read_demo_csv(path: str):
    df = pd.read_csv(path)

    pos = df[["x", "y", "z"]].to_numpy(dtype=float)
    t = df["ros_time"].to_numpy(dtype=float)

    R_cols = ["r11","r12","r13","r21","r22","r23","r31","r32","r33"]
    R_flat = df[R_cols].to_numpy(dtype=float)
    R = R_flat.reshape(-1, 3, 3)  # row-major from columns

    return t, pos, R


# ----------------------------
# Affine: y = s * R * (x - S_c) + T_c
# ----------------------------

@dataclass
class AffineTransform:
    do_scale: bool = False
    do_rotation: bool = True
    scale: float = 1.0
    rotation_matrix: np.ndarray = None
    S_centroid: np.ndarray = None
    T_centroid: np.ndarray = None

    def fit(self, source_points: np.ndarray, target_points: np.ndarray):
        assert source_points.shape == target_points.shape
        assert source_points.shape[1] == 3

        self.S_centroid = np.mean(source_points, axis=0)
        self.T_centroid = np.mean(target_points, axis=0)

        S0 = source_points - self.S_centroid
        T0 = target_points - self.T_centroid

        H = S0.T @ T0
        rank_H = np.linalg.matrix_rank(H)

        if (not self.do_rotation) or (rank_H < 3):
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
            num = np.sum(S_rot * T0)
            den = np.sum(S_rot ** 2) + 1e-12
            self.scale = float(num / den)
        else:
            self.scale = 1.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        X0 = X - self.S_centroid
        Y0 = (self.scale * (self.rotation_matrix @ X0.T)).T
        return Y0 + self.T_centroid

    def jacobian(self) -> np.ndarray:
        return self.scale * self.rotation_matrix


# ----------------------------
# Transport map: phi(x) = gamma(x) + psi(gamma(x))
# ----------------------------

@dataclass
class TransportMap:
    affine: AffineTransform
    gp: GaussianProcessRegressor

    @staticmethod
    def make_default_gp(optimizer=None) -> GaussianProcessRegressor:
        # Fixed-ish defaults; with only 4 keypoints, full optimization can be unstable.
        kernel = C(1.0) * RBF(length_scale=[0.05, 0.05, 0.05]) + WhiteKernel(noise_level=1e-6)
        return GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-10,
            normalize_y=True,
            optimizer=optimizer,
            n_restarts_optimizer=5
        )

    @classmethod
    def fit_from_keypoints(cls, source_kp: np.ndarray, target_kp: np.ndarray,
                           do_scale=False, do_rotation=True, gp_optimizer=None):
        affine = AffineTransform(do_scale=do_scale, do_rotation=do_rotation)
        affine.fit(source_kp, target_kp)

        Xk = affine.predict(source_kp)      # GP input in intermediate space
        Yk = target_kp - Xk                 # residual output

        gp = cls.make_default_gp(optimizer=gp_optimizer)
        gp.fit(Xk, Yk)

        return cls(affine=affine, gp=gp)

    def transport_positions(self, X: np.ndarray) -> np.ndarray:
        X_aff = self.affine.predict(X)
        res = self.gp.predict(X_aff)
        return X_aff + res

    def jacobian(self, X: np.ndarray) -> np.ndarray:
        """
        Approx Jacobian J_phi at points X using finite differences on GP residual:
          phi(x) = gamma(x) + psi(gamma(x))
          J_phi = J_g + J_psi(gamma(x)) * J_g
        sklearn GPR doesn't expose analytic derivatives -> finite diff in gamma-space.
        """
        eps = 1e-4
        X_aff = self.affine.predict(X)
        Jg = self.affine.jacobian()  # 3x3 constant

        # Jpsi for each point: 3x3
        Jpsi_all = np.zeros((X.shape[0], 3, 3))

        for k in range(3):
            d = np.zeros(3)
            d[k] = eps
            plus = self.gp.predict(X_aff + d)
            minus = self.gp.predict(X_aff - d)
            dpsi_dxa = (plus - minus) / (2 * eps)  # Nx3
            Jpsi_all[:, :, k] = dpsi_dxa  # column k

        # J_phi = Jg + Jpsi @ Jg
        Jphi = np.empty_like(Jpsi_all)
        for i in range(X.shape[0]):
            Jphi[i] = Jg + (Jpsi_all[i] @ Jg)
        return Jphi

    def transport_orientations(self, X: np.ndarray, R: np.ndarray) -> np.ndarray:
        """
        Transport orientation via Jacobian pushforward and re-orthonormalize:
          M = J_phi(x) @ R
          R_hat = closest proper rotation to M (polar decomposition)
        """
        J = self.jacobian(X)
        R_hat = np.zeros_like(R)
        for i in range(X.shape[0]):
            M = J[i] @ R[i]
            U, _ = polar(M)  # U orthogonal
            if np.linalg.det(U) < 0:
                U[:, -1] *= -1
            R_hat[i] = U
        return R_hat


# ----------------------------
# Plot helpers
# ----------------------------

def set_axes_equal(ax):
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])
    r = 0.5 * max([x_range, y_range, z_range])

    x_mid = np.mean(x_limits)
    y_mid = np.mean(y_limits)
    z_mid = np.mean(z_limits)

    ax.set_xlim3d([x_mid - r, x_mid + r])
    ax.set_ylim3d([y_mid - r, y_mid + r])
    ax.set_zlim3d([z_mid - r, z_mid + r])

def compute_plot_limits(*point_sets, margin=0.2):
    pts = np.vstack([p for p in point_sets if p is not None and len(p) > 0])
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    span = maxs - mins
    mins = mins - margin * span
    maxs = maxs + margin * span
    return mins, maxs

def draw_frame_axes(ax, p, R, axis_len, lines_xyz):
    """
    Update 3 Line3D objects (x,y,z axes) to draw a frame at position p with rotation R.
    lines_xyz: tuple/list of 3 matplotlib 3D line artists
    """
    # Column vectors of R are the axes directions in world coords
    ex = R[:, 0] * axis_len
    ey = R[:, 1] * axis_len
    ez = R[:, 2] * axis_len

    # x-axis
    lines_xyz[0].set_data([p[0], p[0] + ex[0]], [p[1], p[1] + ex[1]])
    lines_xyz[0].set_3d_properties([p[2], p[2] + ex[2]])
    # y-axis
    lines_xyz[1].set_data([p[0], p[0] + ey[0]], [p[1], p[1] + ey[1]])
    lines_xyz[1].set_3d_properties([p[2], p[2] + ey[2]])
    # z-axis
    lines_xyz[2].set_data([p[0], p[0] + ez[0]], [p[1], p[1] + ez[1]])
    lines_xyz[2].set_3d_properties([p[2], p[2] + ez[2]])


# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default="/home/sophia/fr3_ws/src/policy_transport/data/demo.csv")
    ap.add_argument("--source_kp", default="/home/sophia/fr3_ws/src/policy_transport/data/source_keypoints.csv")
    ap.add_argument("--target_kp", default="/home/sophia/fr3_ws/src/policy_transport/data/target_keypoints.csv")
    ap.add_argument("--stride", type=int, default=5,
                    help="Downsample factor for animation frames (e.g., 5 = take every 5th row).")
    ap.add_argument("--axis_len", type=float, default=0.06,
                    help="Length of the drawn EE axes (meters).")
    ap.add_argument("--optimize_kernel", action="store_true",
                    help="Enable GP kernel hyperparameter optimization (may be unstable with 4 keypoints).")
    ap.add_argument("--save_mp4", default=None,
                    help="If set, save animation to this mp4 path (requires ffmpeg).")
    args = ap.parse_args()

    # Load data
    source_kp = read_keypoints_csv(args.source_kp)
    target_kp = read_keypoints_csv(args.target_kp)
    t, X, R = read_demo_csv(args.demo)

    # Downsample for speed
    stride = max(1, args.stride)
    t = t[::stride]
    X = X[::stride]
    R = R[::stride]

    # Fit transport map
    gp_optimizer = "fmin_l_bfgs_b" if args.optimize_kernel else None
    transport = TransportMap.fit_from_keypoints(
        source_kp, target_kp,
        do_scale=False,
        do_rotation=True,
        gp_optimizer=gp_optimizer
    )

    # Transport trajectory
    X_hat = transport.transport_positions(X)
    R_hat = transport.transport_orientations(X, R)

    # Sanity check keypoints
    kp_mapped = transport.transport_positions(source_kp)
    kp_err = np.linalg.norm(kp_mapped - target_kp, axis=1)
    print(f"[check] keypoint transport errors (m): {kp_err} | mean={kp_err.mean():.9f}")

    # Figure setup
    fig = plt.figure(figsize=(12, 6))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")

    ax1.set_title("Demo (source space)")
    ax2.set_title("Transported demo (target space)")

    for ax in (ax1, ax2):
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")

        # keypoints
        ax.scatter(source_kp[:, 0], source_kp[:, 1], source_kp[:, 2],
                   marker="s", label="source keypoints")
        ax.scatter(target_kp[:, 0], target_kp[:, 1], target_kp[:, 2],
                   marker="^", label="target keypoints")

    # Use shared limits for comparability
    mins, maxs = compute_plot_limits(X, X_hat, source_kp, target_kp, margin=0.2)
    for ax in (ax1, ax2):
        ax.set_xlim(mins[0], maxs[0])
        ax.set_ylim(mins[1], maxs[1])
        ax.set_zlim(mins[2], maxs[2])
        set_axes_equal(ax)
        ax.legend(loc="upper left")

    # Traces + EE points
    trace1, = ax1.plot([], [], [], linewidth=2)
    trace2, = ax2.plot([], [], [], linewidth=2)
    ee1, = ax1.plot([], [], [], marker="o", linestyle="", markersize=6)
    ee2, = ax2.plot([], [], [], marker="o", linestyle="", markersize=6)

    # EE axes as 3 lines each (x,y,z). We don't set colors explicitly as requested.
    # If you later WANT colors, we can set x=red,y=green,z=blue.
    fx1, = ax1.plot([], [], [], linewidth=2)
    fy1, = ax1.plot([], [], [], linewidth=2)
    fz1, = ax1.plot([], [], [], linewidth=2)

    fx2, = ax2.plot([], [], [], linewidth=2)
    fy2, = ax2.plot([], [], [], linewidth=2)
    fz2, = ax2.plot([], [], [], linewidth=2)

    lines1 = (fx1, fy1, fz1)
    lines2 = (fx2, fy2, fz2)

    def update(i):
        # Source trace
        xs = X[: i + 1, 0]
        ys = X[: i + 1, 1]
        zs = X[: i + 1, 2]
        trace1.set_data(xs, ys)
        trace1.set_3d_properties(zs)
        ee1.set_data([X[i, 0]], [X[i, 1]])
        ee1.set_3d_properties([X[i, 2]])

        # Target (transported) trace
        xt = X_hat[: i + 1, 0]
        yt = X_hat[: i + 1, 1]
        zt = X_hat[: i + 1, 2]
        trace2.set_data(xt, yt)
        trace2.set_3d_properties(zt)
        ee2.set_data([X_hat[i, 0]], [X_hat[i, 1]])
        ee2.set_3d_properties([X_hat[i, 2]])

        # Orientation axes (full frame)
        draw_frame_axes(ax1, X[i], R[i], args.axis_len, lines1)
        draw_frame_axes(ax2, X_hat[i], R_hat[i], args.axis_len, lines2)

        return (trace1, trace2, ee1, ee2, fx1, fy1, fz1, fx2, fy2, fz2)

    ani = FuncAnimation(fig, update, frames=len(X), interval=30, blit=False)

    if args.save_mp4:
        ani.save(args.save_mp4, dpi=150)
        print(f"Saved animation to {args.save_mp4}")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
