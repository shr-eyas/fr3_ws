#!/usr/bin/env python3
"""
Policy Transport core (no ROS code).

Implements "paper-style" transport:
1) Fit a global affine map A,b from source keypoints -> target keypoints
2) Learn non-affine residual psi with a GP: psi(affine_source) ≈ (target - affine(source))
3) Transport demo:
    x_hat = A x + b + psi(Ax+b)
4) Transport velocities using Jacobian:
    J_phi(x) = A + J_psi(Ax+b) * A
    xdot_hat = J_phi(x) * xdot_demo
5) Fit policy GP: x_hat -> xdot_hat

Notes:
- We use full 3D, but you can set z handling in main.py (2D mode).
- Hyperparameter optimization can be turned on/off via optimizer argument.
"""

import numpy as np
from scipy import linalg
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel


# ------------------------- utilities -------------------------

def clamp_norm(v, vmax):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        return v
    if n > vmax:
        return v * (vmax / n)
    return v


def read_keypoints_csv(path):
    """
    Reads 4x3 keypoints from CSV. Accepts either:
      - header row with x,y,z
      - or raw rows "x,y,z"
    Returns (4,3) float array.
    """
    import csv

    rows = []
    with open(path, "r") as f:
        snip = f.read(1024)
        f.seek(0)
        has_header = ("x" in snip and "y" in snip and "z" in snip and "," in snip)

        if has_header:
            reader = csv.DictReader(f)
            for r in reader:
                try:
                    rows.append([float(r["x"]), float(r["y"]), float(r["z"])])
                except Exception:
                    continue
        else:
            reader = csv.reader(f)
            for r in reader:
                if len(r) < 3:
                    continue
                try:
                    rows.append([float(r[0]), float(r[1]), float(r[2])])
                except Exception:
                    continue

    P = np.array(rows, dtype=float)
    if P.shape[0] < 4:
        raise RuntimeError(f"Need >= 4 keypoints in {path}, got {P.shape[0]}")
    return P[:4]


def order_corners_tl_tr_br_bl(points4):
    """
    Ensure a consistent ordering TL,TR,BR,BL based on XY only.
    If your CSV is already TL,TR,BR,BL you can skip this, but it prevents silent flips.
    """
    P = np.asarray(points4, dtype=float).reshape(4, 3)
    xy = P[:, :2]
    c = xy.mean(axis=0)
    ang = np.arctan2(xy[:, 1] - c[1], xy[:, 0] - c[0])
    idx = np.argsort(ang)  # CCW
    Q = P[idx]

    # rotate so index 0 is "top-left-ish": minimal (x+y) in XY
    anchor = np.argmin(Q[:, 0] + Q[:, 1])
    Q = np.roll(Q, -anchor, axis=0)

    # After this, order is CCW starting near TL; map to TL,TR,BR,BL by CCW convention:
    # Q[0]=TL, Q[1]=TR, Q[2]=BR, Q[3]=BL (assuming standard axes).
    return Q


# ------------------------- transforms -------------------------

class AffineTransform:
    """
    Full affine: x' = A x + b
    Fit by least squares on keypoints.
    (The "rigid SVD" in your 2D sim is a special case; the paper allows more general maps.)
    """
    def __init__(self):
        self.A = None  # (D,D)
        self.b = None  # (D,)

    def fit(self, source, target):
        source = np.asarray(source, dtype=float)
        target = np.asarray(target, dtype=float)
        assert source.shape == target.shape
        N, D = source.shape

        # Solve for [A|b] in one shot: target = source * A^T + b
        X = np.hstack([source, np.ones((N, 1))])  # (N, D+1)
        Y = target                                # (N, D)

        # Least squares: X * W = Y, where W is (D+1, D)
        W, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
        A_T = W[:D, :]          # (D, D)
        b = W[D, :]             # (D,)
        self.A = A_T.T
        self.b = b

    def transport(self, points):
        points = np.asarray(points, dtype=float)
        return (points @ self.A.T) + self.b

    def derivative(self, points):
        points = np.asarray(points, dtype=float)
        N = points.shape[0]
        return np.repeat(self.A[np.newaxis, :, :], N, axis=0)


class GaussianProcess:
    """
    GP wrapper providing:
      - predict(x)
      - derivative(x): Jacobian of predictive mean wrt x
    Works for multi-output Y by fitting one GP with multi-target (sklearn supports this).
    """
    def __init__(self, kernel, alpha=1e-10, optimizer=None, normalize_y=True, n_restarts_optimizer=0):
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=alpha,
            optimizer=optimizer,
            normalize_y=normalize_y,
            n_restarts_optimizer=n_restarts_optimizer,
        )
        self.kernel = kernel
        self.alpha = alpha

        self.X = None
        self.Y = None
        self.weights = None
        self.K_inv = None
        self.n_features = None
        self.length_scale = None
        self.prior_var = None
        self.noise_var_ = None
        self.kernel_ = None

    def fit(self, X, Y):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        self.X = X
        self.Y = Y
        self.n_features = X.shape[1]

        self.gp.fit(self.X, self.Y)
        self.kernel_ = self.gp.kernel_
        params = self.kernel_.get_params()

        # expected form: (ConstantKernel * RBF) + WhiteKernel
        self.length_scale = params.get("k1__k2__length_scale", params.get("k1__length_scale", 1.0))
        self.prior_var = params.get("k1__k1__constant_value", params.get("k1__constant_value", 1.0))
        noise_level = params.get("k2__noise_level", params.get("k1__k2__noise_level", 1e-6))

        self.noise_var_ = float(self.gp.alpha) + float(noise_level)

        K = self.kernel_(self.X, self.X) + self.noise_var_ * np.eye(len(self.X))
        # Solve K * W = Y
        self.weights = linalg.solve(K, self.Y, assume_a="pos")
        self.K_inv = linalg.inv(K)

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        return np.asarray(self.gp.predict(x), dtype=float)

    def derivative(self, x):
        """
        Jacobian of mean: d f(x) / d x
        Returns shape: (M, Out, D)
        """
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x.reshape(1, -1)

        M = x.shape[0]
        D = self.n_features
        Out = self.Y.shape[1]

        lscale = np.array(self.length_scale, dtype=float)
        if lscale.ndim == 0:
            lscale = np.full((D,), float(lscale))
        lscale = lscale.reshape(1, 1, D)  # (1,1,D)

        # k(x, X): (M, N)
        k_star = self.kernel_(x, self.X)

        # diff: (N, M, D)
        Xr = self.X[:, np.newaxis, :]     # (N,1,D)
        xr = x[np.newaxis, :, :]          # (1,M,D)
        diff = Xr - xr                    # (N,M,D)

        # dk/dx = (X - x)/l^2 * k
        coeff = diff / (lscale ** 2)      # (N,M,D)
        kT = k_star.T[:, :, np.newaxis]   # (N,M,1)
        dk_dx = coeff * kT                # (N,M,D)

        # weights: (N,Out) -> J: (M,Out,D)
        J = np.einsum("no,nmd->mod", self.weights, dk_dx)
        return J


# ------------------------- main PT routine -------------------------

def transport_demo_and_fit_policy(
    demo_pos,
    demo_vel,
    source_kp_4,
    target_kp_4,
    psi_length=(0.15, 0.15, 1.0),
    policy_length=(0.06, 0.06, 0.20),
    psi_noise=1e-4,
    policy_noise=1e-4,
    optimize_hyperparams=False,
    n_restarts=3,
):
    """
    Returns dict:
      affine, psi, policy, x_hat, xdot_hat, source_kp, target_kp
    """
    demo_pos = np.asarray(demo_pos, dtype=float)
    demo_vel = np.asarray(demo_vel, dtype=float)

    source_kp_4 = order_corners_tl_tr_br_bl(np.asarray(source_kp_4, dtype=float))
    target_kp_4 = order_corners_tl_tr_br_bl(np.asarray(target_kp_4, dtype=float))

    # --- affine fit ---
    affine = AffineTransform()
    affine.fit(source_kp_4, target_kp_4)

    affine_source = affine.transport(source_kp_4)
    residual = target_kp_4 - affine_source  # (4,3)

    # --- kernels with anisotropic length scales ---
    psi_length = np.array(psi_length, dtype=float)
    policy_length = np.array(policy_length, dtype=float)

    amp_bounds = (1e-3, 1e3)
    noise_bounds = (1e-8, 1e-2)

    # loose bounds so optimizer can adjust (meters)
    psi_ls_bounds = np.array([(1e-3, 2.0), (1e-3, 2.0), (1e-2, 5.0)], dtype=float)
    pol_ls_bounds = np.array([(1e-3, 1.0), (1e-3, 1.0), (1e-3, 2.0)], dtype=float)

    psi_kernel = (
        ConstantKernel(1.0, constant_value_bounds=amp_bounds)
        * RBF(length_scale=psi_length, length_scale_bounds=psi_ls_bounds)
        + WhiteKernel(noise_level=psi_noise, noise_level_bounds=noise_bounds)
    )

    policy_kernel = (
        ConstantKernel(1.0, constant_value_bounds=amp_bounds)
        * RBF(length_scale=policy_length, length_scale_bounds=pol_ls_bounds)
        + WhiteKernel(noise_level=policy_noise, noise_level_bounds=noise_bounds)
    )

    optimizer = "fmin_l_bfgs_b" if optimize_hyperparams else None
    restarts = int(n_restarts) if optimize_hyperparams else 0

    psi = GaussianProcess(
        kernel=psi_kernel,
        alpha=1e-8,
        optimizer=optimizer,
        normalize_y=True,
        n_restarts_optimizer=restarts,
    )
    policy = GaussianProcess(
        kernel=policy_kernel,
        alpha=1e-8,
        optimizer=optimizer,
        normalize_y=True,
        n_restarts_optimizer=restarts,
    )

    # --- fit psi on 4 residual samples ---
    psi.fit(affine_source, residual)

    # --- transport demo positions ---
    affine_demo = affine.transport(demo_pos)         # (N,3)
    psi_mean = psi.predict(affine_demo)              # (N,3)
    x_hat = affine_demo + psi_mean                   # (N,3)

    # --- transport velocities using Jacobian ---
    A = affine.derivative(demo_pos)                  # (N,3,3) constant A
    Jpsi = psi.derivative(affine_demo)               # (N,3,3)

    # J_phi = A + Jpsi * A
    Jphi = A + np.einsum("nij,njk->nik", Jpsi, A)

    xdot_hat = np.einsum("nij,nj->ni", Jphi, demo_vel)

    # --- fit policy GP x_hat -> xdot_hat ---
    policy.fit(x_hat, xdot_hat)

    return {
        "affine": affine,
        "psi": psi,
        "policy": policy,
        "x_hat": x_hat,
        "xdot_hat": xdot_hat,
        "source_kp": source_kp_4,
        "target_kp": target_kp_4,
    }

# """
# Policy Transport core (no ROS code).
# Keeps the logic of your simulation:
# - "Affine" map (rigid in the original code: rotation + translation)
# - Residual GP psi on keypoints
# - Transport demo -> (x_hat, xdot_hat)
# - Fit policy GP: x_hat -> xdot_hat
# """

# import numpy as np
# from scipy import linalg
# from sklearn.gaussian_process import GaussianProcessRegressor
# from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel


# def order_corners_xy(P):
#     """
#     Make 4 corners consistent in XY.
#     P: (4,3)
#     Returns: (4,3) CCW order, rotated so index 0 is smallest (x+y).
#     """
#     P = np.asarray(P, dtype=float)
#     if P.shape[0] != 4:
#         return P

#     c = P[:, :2].mean(axis=0)
#     ang = np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0])
#     idx = np.argsort(ang)   # CCW
#     Q = P[idx]
#     anchor = np.argmin(Q[:, 0] + Q[:, 1])
#     Q = np.roll(Q, -anchor, axis=0)
#     return Q


# class AffineTransform:
#     """
#     NOTE: This matches your original sim code:
#     It's actually a RIGID transform (rotation + translation), not full affine.
#     For many tasks, full affine may be better, but we keep your logic consistent.
#     """
#     def __init__(self):
#         self.source_centroid = None
#         self.target_centroid = None
#         self.rotation_matrix = None  # (D,D)

#     def fit(self, source, target):
#         source = np.asarray(source, dtype=float)
#         target = np.asarray(target, dtype=float)
#         assert source.shape == target.shape
#         D = source.shape[1]

#         self.source_centroid = np.mean(source, axis=0)
#         self.target_centroid = np.mean(target, axis=0)

#         source_centered = source - self.source_centroid
#         target_centered = target - self.target_centroid

#         H = source_centered.T @ target_centered
#         U, S, Vt = np.linalg.svd(H)
#         V = Vt.T
#         R = V @ U.T

#         # reflection handling
#         if np.linalg.det(R) < 0:
#             V[:, -1] *= -1
#             R = V @ U.T

#         self.rotation_matrix = R
#         assert self.rotation_matrix.shape == (D, D)

#     def transport(self, points):
#         points = np.asarray(points, dtype=float)
#         return (points - self.source_centroid) @ self.rotation_matrix.T + self.target_centroid

#     def derivative(self, points):
#         points = np.asarray(points, dtype=float)
#         return np.repeat(self.rotation_matrix[np.newaxis, :, :], points.shape[0], axis=0)


# # class GaussianProcess:
# #     """
# #     Wrapper around sklearn GP with an explicit derivative() like your sim.
# #     """
# #     def __init__(self, kernel, alpha=1e-10, optimizer=None):
# #         self.gp = GaussianProcessRegressor(kernel=kernel, alpha=alpha, optimizer=optimizer)
# #         self.kernel = kernel
# #         self.alpha = alpha

# #         # set after fit
# #         self.X = None
# #         self.Y = None
# #         self.K_inv = None
# #         self.weights = None
# #         self.n_features = None
# #         self.prior_var = None
# #         self.length_scale = None
# #         self.noise_var_ = None

# #     def fit(self, X, Y):
# #         X = np.asarray(X, dtype=float)
# #         Y = np.asarray(Y, dtype=float)
# #         self.X = X
# #         self.Y = Y
# #         self.n_features = X.shape[1]

# #         self.gp.fit(self.X, self.Y)
# #         self.kernel_ = self.gp.kernel_

# #         # Try to extract RBF + constant + noise params robustly
# #         params = self.kernel_.get_params()
# #         # Most likely structure: (Constant * RBF) + White
# #         self.length_scale = params.get('k1__k2__length_scale', params.get('k1__length_scale', 1.0))
# #         self.prior_var = params.get('k1__k1__constant_value', params.get('k1__constant_value', 1.0))
# #         noise_level = params.get('k2__noise_level', params.get('k1__k2__noise_level', 1e-3))

# #         self.noise_var_ = float(self.gp.alpha) + float(noise_level)

# #         K = self.kernel_(self.X, self.X) + self.noise_var_ * np.eye(len(self.X))
# #         self.weights = linalg.solve(K, self.Y, assume_a='pos')
# #         self.K_inv = linalg.inv(K)

# #     def predict(self, x, return_std=False, return_cov=False):
# #         return self.gp.predict(x, return_std=return_std, return_cov=return_cov)

# #     def derivative(self, x):
# #         """
# #         Returns J = d(mean)/dx at query x
# #         Output shape: (M, Out, D)
# #         """
# #         x = np.asarray(x, dtype=float)
# #         if x.ndim == 1:
# #             x = x.reshape(1, -1)

# #         M = x.shape[0]
# #         D = self.n_features
# #         Out = self.Y.shape[1]

# #         lscale = np.array(self.length_scale, dtype=float)
# #         if lscale.ndim == 0:
# #             lscale = np.full((D,), float(lscale))
# #         lscale = lscale.reshape(1, 1, D)

# #         # k(x, X) : (M, N)
# #         k_star = self.kernel_(x, self.X)  # (M, N)

# #         # diff: (N, M, D)
# #         Xr = self.X[:, np.newaxis, :]   # (N,1,D)
# #         xr = x[np.newaxis, :, :]        # (1,M,D)
# #         diff = Xr - xr                  # (N,M,D)

# #         # dk/dx for RBF-like kernels: (x_i - X_n)/l^2 * k
# #         # Here we use diff/(l^2) * k
# #         coeff = diff / (lscale ** 2)    # (N,M,D)
# #         kT = k_star.T[:, :, np.newaxis] # (N,M,1)
# #         dk_dx = coeff * kT              # (N,M,D)

# #         # weights: (N,Out); dk_dx: (N,M,D) -> J: (M,Out,D)
# #         J = np.einsum('no,nmd->mod', self.weights, dk_dx)
# #         return J


# class GaussianProcess():

#     def __init__(self, kernel, alpha=1e-10, optimizer='fmin_l_bfgs_b', n_targets=None):
#         self.gp = GaussianProcessRegressor(kernel=kernel, alpha=alpha, optimizer=optimizer, n_targets=n_targets)      
#         self.kernel = kernel
#         self.alpha = alpha

#     def fit(self, X, Y):
#         self.X = X
#         self.Y = Y
#         self.n_features = np.shape(self.X)[1]
#         self.n_samples  = np.shape(self.X)[0]
#         self.n_outputs  = np.shape(self.Y)[1]

#         self.gp.fit(self.X, self.Y)

#         self.kernel         = self.gp.kernel_
#         self.kernel_params_ = [self.kernel.get_params()['k1__k2__length_scale'], self.kernel.get_params()['k1']]
#         self.noise_var_     = self.gp.alpha + self.kernel.get_params()['k2__noise_level']
#         self.prior_var      = self.kernel.get_params()['k1__k1__constant_value']
#         K_                  = self.kernel(self.X, self.X) + (self.noise_var_ * np.eye(len(self.X)))
#         self.K      = K_
#         self.K_inv  = np.linalg.inv(K_)

#     def predict(self, x, return_std=False, return_cov=False):
#         if return_std==True:
#             [y, std] = self.gp.predict(x, return_std=return_std)
#             return np.array(y), np.array(std-np.sqrt(self.kernel.get_params()['k2__noise_level']))
#         if return_cov==True:
#             [y, cov] = self.gp.predict(x, return_cov=return_cov)
#             return np.array(y), np.array(cov)
#         else:
#             y = self.gp.predict(x, return_std=return_std)
#             return np.array(y)
    
#     def derivative(self, x, return_var=False): 
#         lscale  = self.kernel_params_[0].reshape(-1,1)
#         alfa    = linalg.solve(self.K, self.Y)
#         k_star  = self.kernel(x, self.X)
#         X_T     = (self.X).transpose()
#         x_T     = x.transpose()
#         X_reshaped = X_T[:,  np.newaxis,:]
#         x_reshaped = x_T[:,  :, np.newaxis]
#         lascale_rehaped = lscale[:,  :, np.newaxis]

#         # Calculate the difference
#         difference_matrix =  X_reshaped - x_reshaped
        
#         coefficient = difference_matrix/ ( lascale_rehaped** 2) 

#         #coefficient of dk_dx_prime that multiplies the kernel itself  (x - x_prime)/sigma_l**2
#         dk_star_dx =  coefficient * k_star
#         dk_star_dx_transpose = dk_star_dx.transpose(1, 0, 2)
#         df_dx = dk_star_dx_transpose @ alfa 
#         df_dx = df_dx.transpose(0, 2, 1)

#         if return_var==True:
#             # dk2_dx_dx_prime: Sigma_v/sigma_l**2
#             # dk_star_dx_transpose= dk_star_dx.transpose(1,0,2)
#             dk_star_dx_K_inv_ = dk_star_dx @ self.K_inv

#             diag_k_K_inv_k = np.sum(dk_star_dx_K_inv_ * dk_star_dx, axis=2)
#             var = self.prior_var/(lscale**2) - diag_k_K_inv_k
#             Sigma_df_dx = np.repeat(var[np.newaxis, :,:], self.n_outputs, axis=0)
#             Sigma_df_dx = Sigma_df_dx.transpose(2,0,1)
#             return df_dx, Sigma_df_dx
#         return df_dx 



# def transport_demo_and_fit_policy(
#     demo_pos,
#     demo_vel,
#     source_kp_4,
#     target_kp_4,
#     psi_length=0.1,
#     psi_noise=1e-4,
#     policy_length=0.1,
#     policy_noise=1e-3,
# ):
#     """
#     Inputs:
#       demo_pos: (N,3)
#       demo_vel: (N,3)  (velocity in same frame as demo_pos)
#       source_kp_4: (4,3)
#       target_kp_4: (4,3)

#     Returns:
#       dict with:
#         affine, psi, policy, x_hat, xdot_hat
#     """

#     demo_pos = np.asarray(demo_pos, dtype=float)
#     demo_vel = np.asarray(demo_vel, dtype=float)

#     # Enforce consistent corner ordering (critical!)
#     source_kp_4 = order_corners_xy(np.asarray(source_kp_4, dtype=float))
#     target_kp_4 = order_corners_xy(np.asarray(target_kp_4, dtype=float))

#     # Objects
#     affine = AffineTransform()

#     psi_kernel = ConstantKernel(1.0) * RBF(length_scale=psi_length) + WhiteKernel(noise_level=psi_noise)
#     psi = GaussianProcess(kernel=psi_kernel, alpha=1e-6)

#     policy_kernel = ConstantKernel(1.0) * RBF(length_scale=policy_length) + WhiteKernel(noise_level=policy_noise)
#     policy = GaussianProcess(kernel=policy_kernel, alpha=1e-6)

#     # === Fit transport map on 4 points ===
#     affine.fit(source_kp_4, target_kp_4)
#     affine_source = affine.transport(source_kp_4)
#     residual = target_kp_4 - affine_source

#     # Fit psi on 4 points (residual)
#     psi.fit(affine_source, residual)

#     # === Transport demo positions ===
#     affine_demo = affine.transport(demo_pos)
#     psi_mean = psi.predict(affine_demo)
#     x_hat = affine_demo + psi_mean

#     # === Transport velocities ===
#     A = affine.derivative(demo_pos)         # (N,3,3) constant rotation repeated
#     Jpsi = psi.derivative(affine_demo)      # (N,3,3) because psi outputs 3D residual

#     # Jphi = Jpsi * A + A
#     Jphi = np.einsum('nij,njk->nik', Jpsi, A) + A

#     x_dot_spatial = np.einsum('nij,nj->ni', Jphi, demo_vel)

#     x_dot_hat = x_dot_spatial

#     policy.fit(x_hat, x_dot_hat)

#     return {
#         "affine": affine,
#         "psi": psi,
#         "policy": policy,
#         "x_hat": x_hat,
#         "xdot_hat": x_dot_hat,
#         "source_kp": source_kp_4,
#         "target_kp": target_kp_4,
#     }


# def clamp_norm(v, vmax):
#     v = np.asarray(v, dtype=float)
#     n = np.linalg.norm(v)
#     if n < 1e-12:
#         return v
#     if n > vmax:
#         return v * (vmax / n)
#     return v
