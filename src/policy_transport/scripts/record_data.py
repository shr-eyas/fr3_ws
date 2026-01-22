#!/usr/bin/env python3
import os
import csv
import time
import rospy

from franka_msgs.msg import FrankaState


def mat4_from_colmajor_list(T_list):
    """
    Franka publishes transforms as 16 doubles in column-major order.
    Return a 4x4 nested list T[row][col].
    """
    if len(T_list) != 16:
        raise ValueError(f"Expected 16 elements for 4x4 transform, got {len(T_list)}")
    T = [[0.0]*4 for _ in range(4)]
    # Column-major: element at (row, col) is T_list[col*4 + row]
    for col in range(4):
        for row in range(4):
            T[row][col] = float(T_list[col*4 + row])
    return T


class FrankaPoseLogger:
    def __init__(self):
        self.last_msg = None
        self.msg_count = 0

        topic = rospy.get_param("~topic", "/franka_state_controller/franka_states")
        self.sub = rospy.Subscriber(topic, FrankaState, self.cb, queue_size=1, tcp_nodelay=True)

        # Fixed output path (always overwrite demo.csv)
        self.csv_path = "/home/sophia/fr3_ws/src/policy_transport/data/demo.csv"

        # Ensure directory exists
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)

        # Open in write mode -> overwrites if exists
        self.f = open(self.csv_path, "w", newline="")
        self.writer = csv.writer(self.f)

        # Header: time + xyz + R (row-major r11..r33)
        self.writer.writerow([
            "ros_time",
            "x", "y", "z",
            "r11", "r12", "r13",
            "r21", "r22", "r23",
            "r31", "r32", "r33",
        ])
        self.f.flush()

        rospy.loginfo("Logging to (overwriting): %s", self.csv_path)
        rospy.loginfo("Subscribing to: %s", topic)

    def cb(self, msg: FrankaState):
        self.last_msg = msg
        self.msg_count += 1

    def spin(self):
        rate = rospy.Rate(100)  # 100 Hz sampling
        wrote = 0

        while not rospy.is_shutdown():
            msg = self.last_msg
            if msg is not None:
                # msg.O_T_EE is the 4x4 end-effector transform (flattened col-major)
                T = mat4_from_colmajor_list(msg.O_T_EE)

                # Translation
                x, y, z = T[0][3], T[1][3], T[2][3]

                # Rotation matrix (top-left 3x3), row-major in CSV
                r11, r12, r13 = T[0][0], T[0][1], T[0][2]
                r21, r22, r23 = T[1][0], T[1][1], T[1][2]
                r31, r32, r33 = T[2][0], T[2][1], T[2][2]

                ros_time = rospy.Time.now().to_sec()

                self.writer.writerow([
                    ros_time,
                    x, y, z,
                    r11, r12, r13,
                    r21, r22, r23,
                    r31, r32, r33,
                ])
                wrote += 1

                # Flush occasionally so you don't lose everything on Ctrl+C
                if wrote % 100 == 0:
                    self.f.flush()

            rate.sleep()

    def close(self):
        try:
            self.f.flush()
            self.f.close()
        except Exception:
            pass


def main():
    rospy.init_node("franka_pose_csv_logger", anonymous=True)
    logger = FrankaPoseLogger()
    try:
        logger.spin()
    finally:
        logger.close()
        rospy.loginfo("CSV saved: %s", logger.csv_path)


if __name__ == "__main__":
    main()




# #!/usr/bin/env python3
# import os
# import csv
# import time
# import rospy

# from franka_msgs.msg import FrankaState


# def mat4_from_colmajor_list(T_list):
#     """
#     Franka publishes transforms as 16 doubles in column-major order.
#     Return a 4x4 nested list T[row][col].
#     """
#     if len(T_list) != 16:
#         raise ValueError(f"Expected 16 elements for 4x4 transform, got {len(T_list)}")
#     T = [[0.0]*4 for _ in range(4)]
#     # Column-major: element at (row, col) is T_list[col*4 + row]
#     for col in range(4):
#         for row in range(4):
#             T[row][col] = float(T_list[col*4 + row])
#     return T


# class FrankaPoseLogger:
#     def __init__(self):
#         self.last_msg = None
#         self.msg_count = 0

#         topic = rospy.get_param("~topic", "/franka_state_controller/franka_states")
#         self.sub = rospy.Subscriber(topic, FrankaState, self.cb, queue_size=1, tcp_nodelay=True)

#         # Output CSV path in current working directory
#         stamp = time.strftime("%Y%m%d_%H%M%S")
#         self.csv_path = os.path.join(os.getcwd(), f"franka_ee_pose_{stamp}.csv")

#         self.f = open(self.csv_path, "w", newline="")
#         self.writer = csv.writer(self.f)

#         # Header: time + xyz + R (row-major r11..r33)
#         self.writer.writerow([
#             "ros_time",
#             "x", "y", "z",
#             "r11", "r12", "r13",
#             "r21", "r22", "r23",
#             "r31", "r32", "r33",
#         ])
#         self.f.flush()

#         rospy.loginfo("Logging to: %s", self.csv_path)
#         rospy.loginfo("Subscribing to: %s", topic)

#     def cb(self, msg: FrankaState):
#         self.last_msg = msg
#         self.msg_count += 1

#     def spin(self):
#         rate = rospy.Rate(100)  # 100 Hz sampling
#         wrote = 0

#         while not rospy.is_shutdown():
#             msg = self.last_msg
#             if msg is not None:
#                 # msg.O_T_EE is the 4x4 end-effector transform (flattened col-major)
#                 T = mat4_from_colmajor_list(msg.O_T_EE)

#                 # Translation
#                 x, y, z = T[0][3], T[1][3], T[2][3]

#                 # Rotation matrix (top-left 3x3), row-major in CSV
#                 r11, r12, r13 = T[0][0], T[0][1], T[0][2]
#                 r21, r22, r23 = T[1][0], T[1][1], T[1][2]
#                 r31, r32, r33 = T[2][0], T[2][1], T[2][2]

#                 ros_time = rospy.Time.now().to_sec()

#                 self.writer.writerow([
#                     ros_time,
#                     x, y, z,
#                     r11, r12, r13,
#                     r21, r22, r23,
#                     r31, r32, r33,
#                 ])
#                 wrote += 1

#                 # Flush occasionally so you don't lose everything on Ctrl+C
#                 if wrote % 100 == 0:
#                     self.f.flush()

#             rate.sleep()

#     def close(self):
#         try:
#             self.f.flush()
#             self.f.close()
#         except Exception:
#             pass


# def main():
#     rospy.init_node("franka_pose_csv_logger", anonymous=True)
#     logger = FrankaPoseLogger()
#     try:
#         logger.spin()
#     finally:
#         logger.close()
#         rospy.loginfo("CSV saved: %s", logger.csv_path)


# if __name__ == "__main__":
#     main()
