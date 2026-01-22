#!/usr/bin/env python3
import os
import csv
import numpy as np

import rospy
from geometry_msgs.msg import PoseStamped, TwistStamped
from franka_msgs.msg import FrankaState

from policy_transport import transport_demo_and_fit_policy, clamp_norm, read_keypoints_csv


# -------- demo loading --------

def load_demo_csv_xyzR(csv_path):
    """
    Reads your recorded EE pose CSV.
    Expected columns at least: x,y,z and 9 rotation matrix entries.
    We'll accept a few common naming styles:
      - x,y,z and r00..r22
      - x,y,z and R00..R22
      - x,y,z and O_T_EE (not in CSV) -> not handled here
    If rotation columns are missing, we still run position-only.

    Returns:
      pos: (N,3)
      R:   (N,3,3) or None
    """
    rows = []
    R_rows = []

    def get_float(row, keys):
        for k in keys:
            if k in row:
                return float(row[k])
        raise KeyError(keys)

    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                x = get_float(row, ["x", "X"])
                y = get_float(row, ["y", "Y"])
                z = get_float(row, ["z", "Z"])
                rows.append([x, y, z])

                # try rotation
                rkeys = [
                    ("r00","r01","r02","r10","r11","r12","r20","r21","r22"),
                    ("R00","R01","R02","R10","R11","R12","R20","R21","R22"),
                ]
                R_ok = False
                for ks in rkeys:
                    if all(k in row for k in ks):
                        r = np.array([float(row[k]) for k in ks], dtype=float).reshape(3,3)
                        R_rows.append(r)
                        R_ok = True
                        break
                if not R_ok:
                    # no rotation columns in this row
                    pass
            except Exception:
                continue

    pos = np.array(rows, dtype=float)
    if pos.shape[0] < 10:
        raise RuntimeError(f"Not enough rows parsed from demo CSV: {csv_path}")

    R = None
    if len(R_rows) == len(rows) and len(R_rows) > 0:
        R = np.stack(R_rows, axis=0)

    return pos, R


def finite_difference_velocity(pos, dt):
    v = np.zeros_like(pos)
    v[1:-1] = (pos[2:] - pos[:-2]) / (2.0 * dt)
    v[0] = (pos[1] - pos[0]) / dt
    v[-1] = (pos[-1] - pos[-2]) / dt
    return v


# -------- quaternion helper (only to hold constant orientation) --------

def rotation_to_quat(R):
    tr = np.trace(R)
    if tr > 0.0:
        S = np.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    else:
        if (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
            S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            qw = (R[2, 1] - R[1, 2]) / S
            qx = 0.25 * S
            qy = (R[0, 1] + R[1, 0]) / S
            qz = (R[0, 2] + R[2, 0]) / S
        elif R[1, 1] > R[2, 2]:
            S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            qw = (R[0, 2] - R[2, 0]) / S
            qx = (R[0, 1] + R[1, 0]) / S
            qy = 0.25 * S
            qz = (R[1, 2] + R[2, 1]) / S
        else:
            S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            qw = (R[1, 0] - R[0, 1]) / S
            qx = (R[0, 2] + R[2, 0]) / S
            qy = (R[1, 2] + R[2, 1]) / S
            qz = 0.25 * S

    q = np.array([qx, qy, qz, qw], dtype=float)
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([0, 0, 0, 1], dtype=float)


# -------- ROS node --------

class PolicyTransportNode:
    def __init__(self):
        # params
        self.rate_hz = float(rospy.get_param("~rate_hz", 100.0))
        self.dt = 1.0 / self.rate_hz
        self.vmax = float(rospy.get_param("~vmax", 0.5))

        self.demo_csv = rospy.get_param("~demo_csv", "/home/sophia/fr3_ws/franka_ee_pose_20260111_132207.csv")

        self.data_dir = rospy.get_param("~data_dir", "/home/sophia/fr3_ws/src/policy_transport/data")
        self.source_kp_csv = rospy.get_param("~source_kp_csv", os.path.join(self.data_dir, "source_keypoints.csv"))
        self.target_kp_csv = rospy.get_param("~target_kp_csv", os.path.join(self.data_dir, "target_keypoints.csv"))

        # lengths
        self.psi_length = rospy.get_param("~psi_length", [0.15, 0.15, 1.0])
        self.policy_length = rospy.get_param("~policy_length", [0.1, 0.1, 0.20])
        self.psi_noise = float(rospy.get_param("~psi_noise", 1e-4))
        self.policy_noise = float(rospy.get_param("~policy_noise", 1e-4))

        # 2D mode
        self.use_planar_xy = bool(rospy.get_param("~use_planar_xy", False))
        # if planar, keep z fixed at current EE z at start (or override)
        self.z_hold = rospy.get_param("~z_hold", None)  # if None, read from current state at start

        # GP optimization (do it ONCE at startup)
        self.optimize_hyperparams = bool(rospy.get_param("~optimize_hyperparams", False))
        self.n_restarts = int(rospy.get_param("~n_restarts", 3))

        # topics
        self.state_topic = rospy.get_param("~state_topic", "/franka_state_controller/franka_states")
        self.pose_topic = rospy.get_param("~pose_topic", "/cartesian_impedance_controller/equilibrium_pose")
        self.twist_topic = rospy.get_param("~twist_topic", "/cartesian_impedance_controller/equilibrium_twist")

        # runtime buffers
        self.state_msg = None
        self.policy = None
        self.x_eq = None
        self.q_eq = None
        self.z0 = None

        # pubs/subs
        self.pub_pose = rospy.Publisher(self.pose_topic, PoseStamped, queue_size=1)
        self.pub_twist = rospy.Publisher(self.twist_topic, TwistStamped, queue_size=1)
        rospy.Subscriber(self.state_topic, FrankaState, self.cb_state, queue_size=1)

        rospy.loginfo(f"[PT] demo_csv: {self.demo_csv}")
        rospy.loginfo(f"[PT] source_kp_csv: {self.source_kp_csv}")
        rospy.loginfo(f"[PT] target_kp_csv: {self.target_kp_csv}")
        rospy.loginfo(f"[PT] use_planar_xy={self.use_planar_xy} vmax={self.vmax} rate={self.rate_hz}Hz")
        rospy.loginfo(f"[PT] optimize_hyperparams={self.optimize_hyperparams} n_restarts={self.n_restarts}")

        # load demo
        demo_pos, _ = load_demo_csv_xyzR(self.demo_csv)
        demo_vel = finite_difference_velocity(demo_pos, self.dt)

        # load keypoints
        source_kp = read_keypoints_csv(self.source_kp_csv)
        target_kp = read_keypoints_csv(self.target_kp_csv)

        # optional planar projection
        if self.use_planar_xy:
            demo_pos_xy = demo_pos[:, :2]
            demo_vel_xy = demo_vel[:, :2]
            source_xy = source_kp[:, :2]
            target_xy = target_kp[:, :2]

            out = transport_demo_and_fit_policy(
                demo_pos=demo_pos_xy,
                demo_vel=demo_vel_xy,
                source_kp_4=source_xy,
                target_kp_4=target_xy,
                psi_length=self.psi_length[:2],            # use xy only
                policy_length=self.policy_length[:2],
                psi_noise=self.psi_noise,
                policy_noise=self.policy_noise,
                optimize_hyperparams=self.optimize_hyperparams,
                n_restarts=self.n_restarts,
            )
            self.policy = out["policy"]
            rospy.loginfo("[PT] trained 2D (XY) policy.")
        else:
            out = transport_demo_and_fit_policy(
                demo_pos=demo_pos,
                demo_vel=demo_vel,
                source_kp_4=source_kp,
                target_kp_4=target_kp,
                psi_length=self.psi_length,
                policy_length=self.policy_length,
                psi_noise=self.psi_noise,
                policy_noise=self.policy_noise,
                optimize_hyperparams=self.optimize_hyperparams,
                n_restarts=self.n_restarts,
            )
            self.policy = out["policy"]
            rospy.loginfo("[PT] trained 3D policy.")

    def cb_state(self, msg):
        self.state_msg = msg

    def get_current_ee_pose(self):
        """
        FrankaState.O_T_EE is column-major flatten (Fortran order).
        """
        T = np.array(self.state_msg.O_T_EE, dtype=float).reshape(4, 4, order="F")
        x = T[:3, 3].copy()
        R = T[:3, :3].copy()
        q = rotation_to_quat(R)
        return x, q

    def publish_pose_twist(self, x_eq, q_eq, v_cmd):
        ps = PoseStamped()
        ps.header.stamp = rospy.Time.now()
        ps.header.frame_id = "base"
        ps.pose.position.x = float(x_eq[0])
        ps.pose.position.y = float(x_eq[1])
        ps.pose.position.z = float(x_eq[2])
        ps.pose.orientation.x = float(q_eq[0])
        ps.pose.orientation.y = float(q_eq[1])
        ps.pose.orientation.z = float(q_eq[2])
        ps.pose.orientation.w = float(q_eq[3])

        ts = TwistStamped()
        ts.header = ps.header
        ts.twist.linear.x = float(v_cmd[0])
        ts.twist.linear.y = float(v_cmd[1])
        ts.twist.linear.z = float(v_cmd[2])
        ts.twist.angular.x = 0.0
        ts.twist.angular.y = 0.0
        ts.twist.angular.z = 0.0

        self.pub_pose.publish(ps)
        self.pub_twist.publish(ts)

    def run(self):
        rate = rospy.Rate(self.rate_hz)

        # wait for first franka state
        rospy.loginfo("[PT] waiting for FrankaState...")
        while not rospy.is_shutdown() and self.state_msg is None:
            rate.sleep()
        if rospy.is_shutdown():
            return

        # initialize equilibrium at current pose
        x0, q0 = self.get_current_ee_pose()
        self.x_eq = x0.copy()
        self.q_eq = q0.copy()

        if self.z_hold is None:
            self.z0 = float(x0[2])
        else:
            self.z0 = float(self.z_hold)

        rospy.loginfo(f"[PT] starting control. z_hold={self.z0:.6f}")

        while not rospy.is_shutdown():
            x_now, _ = self.get_current_ee_pose()

            if self.use_planar_xy:
                x_query = x_now[:2].reshape(1, -1)
                v_xy = self.policy.predict(x_query)[0]
                v_xy = clamp_norm(v_xy, self.vmax)

                # integrate XY equilibrium, keep Z fixed
                self.x_eq[0] += v_xy[0] * self.dt
                self.x_eq[1] += v_xy[1] * self.dt
                self.x_eq[2] = self.z0

                v_cmd = np.array([v_xy[0], v_xy[1], 0.0], dtype=float)
            else:
                x_query = x_now.reshape(1, -1)
                v = self.policy.predict(x_query)[0]
                v = clamp_norm(v, self.vmax)
                self.x_eq = self.x_eq + v * self.dt
                v_cmd = v

            self.publish_pose_twist(self.x_eq, self.q_eq, v_cmd)
            rate.sleep()


def main():
    rospy.init_node("policy_transport_node", anonymous=True)
    node = PolicyTransportNode()
    node.run()


if __name__ == "__main__":
    main()



# import os
# import csv
# import numpy as np

# import rospy
# from geometry_msgs.msg import PoseStamped, TwistStamped, PolygonStamped
# from franka_msgs.msg import FrankaState  # provided by franka_ros

# from policy_transport import transport_demo_and_fit_policy, clamp_norm


# def load_demo_csv_xyz(csv_path):
#     import csv
#     import numpy as np

#     data = []
#     with open(csv_path, "r") as f:
#         reader = csv.DictReader(f)
#         for row in reader:
#             try:
#                 x = float(row["x"])
#                 y = float(row["y"])
#                 z = float(row["z"])
#                 data.append([x, y, z])
#             except Exception:
#                 continue

#     pos = np.array(data, dtype=float)
#     if pos.shape[0] < 5:
#         raise RuntimeError("Not enough rows parsed from CSV (x,y,z).")
#     return pos



# def finite_difference_velocity(pos, dt):
#     v = np.zeros_like(pos)
#     v[1:-1] = (pos[2:] - pos[:-2]) / (2.0 * dt)
#     v[0] = (pos[1] - pos[0]) / dt
#     v[-1] = (pos[-1] - pos[-2]) / dt
#     return v


# class PolicyTransportNode:
#     def __init__(self):
#         self.demo_csv = rospy.get_param("~demo_csv")
#         self.rate_hz = float(rospy.get_param("~rate_hz", 100.0))
#         self.vmax = float(rospy.get_param("~vmax", 0.5))

#         self.source_topic = rospy.get_param("~source_topic", "/keypoints/source")
#         self.target_topic = rospy.get_param("~target_topic", "/keypoints/target")
#         self.state_topic = rospy.get_param("~state_topic", "/franka_state_controller/franka_states")

#         self.pose_topic = rospy.get_param("~pose_topic", "/cartesian_impedance_controller/equilibrium_pose")
#         self.twist_topic = rospy.get_param("~twist_topic", "/cartesian_impedance_controller/equilibrium_twist")

#         self.psi_length = float(rospy.get_param("~psi_length", 0.5))
#         self.psi_noise = float(rospy.get_param("~psi_noise", 1e-4))
#         self.policy_length = float(rospy.get_param("~policy_length", 1.0))
#         self.policy_noise = float(rospy.get_param("~policy_noise", 1e-4))

#         # buffers
#         self.source_kp = None  # (4,3)
#         self.target_kp = None  # (4,3)
#         self.state_msg = None

#         # trained
#         self.policy = None
#         self.q_eq = None
#         self.x_eq = None

#         # pubs/subs
#         self.pub_pose = rospy.Publisher(self.pose_topic, PoseStamped, queue_size=1)
#         self.pub_twist = rospy.Publisher(self.twist_topic, TwistStamped, queue_size=1)

#         rospy.Subscriber(self.source_topic, PolygonStamped, self.cb_source, queue_size=1)
#         rospy.Subscriber(self.target_topic, PolygonStamped, self.cb_target, queue_size=1)
#         rospy.Subscriber(self.state_topic, FrankaState, self.cb_state, queue_size=1)

#         rospy.loginfo(f"[policy_transport] demo_csv: {self.demo_csv}")
#         rospy.loginfo(f"[policy_transport] keypoints: {self.source_topic} -> {self.target_topic}")
#         rospy.loginfo(f"[policy_transport] publishing: pose={self.pose_topic} twist={self.twist_topic}")
#         rospy.loginfo(f"[policy_transport] rate_hz={self.rate_hz} vmax={self.vmax}")

#         # load demo
#         self.demo_pos = load_demo_csv_xyz(self.demo_csv)
#         self.dt = 1.0 / self.rate_hz
#         self.demo_vel = finite_difference_velocity(self.demo_pos, self.dt)

#         rospy.loginfo(f"[policy_transport] loaded demo samples: {self.demo_pos.shape[0]}")

#     def cb_source(self, msg):
#         pts = np.array([[p.x, p.y, p.z] for p in msg.polygon.points], dtype=float)
#         if pts.shape[0] >= 4:
#             self.source_kp = pts[:4]

#     def cb_target(self, msg):
#         pts = np.array([[p.x, p.y, p.z] for p in msg.polygon.points], dtype=float)
#         if pts.shape[0] >= 4:
#             self.target_kp = pts[:4]

#     def cb_state(self, msg):
#         self.state_msg = msg

#     def get_current_ee_pose(self):
#         T = np.array(self.state_msg.O_T_EE, dtype=float).reshape(4, 4, order="F")
#         x = T[:3, 3].copy()
#         R = T[:3, :3].copy()
#         q = self.rotation_to_quat(R)
#         return x, q

#     @staticmethod
#     def rotation_to_quat(R):
#         """R (3,3) -> (qx,qy,qz,qw)"""
#         # classic conversion
#         tr = np.trace(R)
#         if tr > 0.0:
#             S = np.sqrt(tr + 1.0) * 2.0
#             qw = 0.25 * S
#             qx = (R[2, 1] - R[1, 2]) / S
#             qy = (R[0, 2] - R[2, 0]) / S
#             qz = (R[1, 0] - R[0, 1]) / S
#         else:
#             if (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
#                 S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
#                 qw = (R[2, 1] - R[1, 2]) / S
#                 qx = 0.25 * S
#                 qy = (R[0, 1] + R[1, 0]) / S
#                 qz = (R[0, 2] + R[2, 0]) / S
#             elif R[1, 1] > R[2, 2]:
#                 S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
#                 qw = (R[0, 2] - R[2, 0]) / S
#                 qx = (R[0, 1] + R[1, 0]) / S
#                 qy = 0.25 * S
#                 qz = (R[1, 2] + R[2, 1]) / S
#             else:
#                 S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
#                 qw = (R[1, 0] - R[0, 1]) / S
#                 qx = (R[0, 2] + R[2, 0]) / S
#                 qy = (R[1, 2] + R[2, 1]) / S
#                 qz = 0.25 * S

#         q = np.array([qx, qy, qz, qw], dtype=float)
#         n = np.linalg.norm(q)
#         if n > 1e-12:
#             q /= n
#         else:
#             q = np.array([0, 0, 0, 1], dtype=float)
#         return q

#     def train_once_if_ready(self):
#         if self.policy is not None:
#             return True
#         if self.source_kp is None or self.target_kp is None:
#             return False
#         if self.state_msg is None:
#             return False

#         rospy.loginfo("[policy_transport] Training transport + policy (static keypoints)...")
#         out = transport_demo_and_fit_policy(
#             demo_pos=self.demo_pos,
#             demo_vel=self.demo_vel,
#             source_kp_4=self.source_kp,
#             target_kp_4=self.target_kp,
#             psi_length=self.psi_length,
#             psi_noise=self.psi_noise,
#             policy_length=self.policy_length,
#             policy_noise=self.policy_noise,
#         )
#         self.policy = out["policy"]

#         # initialize equilibrium from current robot pose
#         x0, q0 = self.get_current_ee_pose()
#         self.x_eq = x0.copy()
#         self.q_eq = q0.copy()

#         rospy.loginfo("[policy_transport] Training done. Starting control loop.")
#         return True

#     def publish_pose_twist(self, x_eq, q_eq, v_cmd):
#         ps = PoseStamped()
#         ps.header.stamp = rospy.Time.now()
#         ps.header.frame_id = "base"  # match your setup
#         ps.pose.position.x = float(x_eq[0])
#         ps.pose.position.y = float(x_eq[1])
#         ps.pose.position.z = float(x_eq[2])
#         ps.pose.orientation.x = float(q_eq[0])
#         ps.pose.orientation.y = float(q_eq[1])
#         ps.pose.orientation.z = float(q_eq[2])
#         ps.pose.orientation.w = float(q_eq[3])

#         ts = TwistStamped()
#         ts.header = ps.header
#         ts.twist.linear.x = float(v_cmd[0])
#         ts.twist.linear.y = float(v_cmd[1])
#         ts.twist.linear.z = float(v_cmd[2])
#         ts.twist.angular.x = 0.0
#         ts.twist.angular.y = 0.0
#         ts.twist.angular.z = 0.0

#         self.pub_pose.publish(ps)
#         self.pub_twist.publish(ts)

#     def run(self):
#         rate = rospy.Rate(self.rate_hz)

#         while not rospy.is_shutdown():
#             ready = self.train_once_if_ready()
#             if not ready:
#                 rate.sleep()
#                 continue

#             # current EE position
#             x_now, _ = self.get_current_ee_pose()

#             # predict velocity
#             v = self.policy.predict(x_now.reshape(1, -1))[0]
#             v = clamp_norm(v, self.vmax)

#             # integrate moving equilibrium
#             self.x_eq = self.x_eq + v * self.dt

#             # publish commands
#             self.publish_pose_twist(self.x_eq, self.q_eq, v)

#             rate.sleep()


# def main():
#     rospy.init_node("policy_transport_node", anonymous=True)
#     node = PolicyTransportNode()
#     node.run()


# if __name__ == "__main__":
#     main()
