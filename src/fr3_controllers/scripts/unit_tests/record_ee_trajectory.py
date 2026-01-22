#!/usr/bin/env python3
import rospy
from franka_msgs.msg import FrankaState
import numpy as np
import csv
import os
import sys
import select
import termios
import tty

# --------------------------
# CONFIGURATION
# --------------------------
FOLDER = os.path.expanduser("~/data")
TOPIC = "/fr3_right/franka_state_controller/franka_states"
RATE_HZ = 100  # Hz (should match your control loop, e.g. 100 or 1000)

# --------------------------
# GLOBAL VARIABLES
# --------------------------
latest_msg = None
recording = True
start_time = None


# --------------------------
# HELPER FUNCTIONS
# --------------------------
def get_key():
    """Non-blocking keyboard input to stop logging."""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        [i, _, _] = select.select([sys.stdin], [], [], 0.1)
        key = sys.stdin.read(1) if i else None
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    return key


def next_filename():
    """Create incrementing filenames in ~/data/trajectory_N.csv"""
    os.makedirs(FOLDER, exist_ok=True)
    i = 1
    while True:
        fname = os.path.join(FOLDER, f"trajectory_{i}.csv")
        if not os.path.exists(fname):
            return fname
        i += 1


def franka_callback(msg):
    global latest_msg
    latest_msg = msg


# --------------------------
# MAIN LOGGER
# --------------------------
def logger():
    global recording, start_time

    rospy.init_node("fr3_ee_trajectory_logger", anonymous=True)
    rospy.Subscriber(TOPIC, FrankaState, franka_callback)

    filename = next_filename()
    rospy.loginfo(f"Recording end-effector trajectory to {filename}")
    print("\n[INFO] Logging started. Press 'q' + ENTER to stop.\n")

    csv_file = open(filename, "w", newline="")
    csv_writer = csv.writer(csv_file)
    header = ["time", "x", "y", "z", "xd", "yd", "zd", "xdd", "ydd", "zdd"]
    csv_writer.writerow(header)
    csv_file.flush()

    rate = rospy.Rate(RATE_HZ)
    start_time = rospy.Time.now().to_sec()

    while not rospy.is_shutdown() and recording:
        key = get_key()
        if key == "q":
            print("[INFO] Stopping recording...")
            recording = False
            break

        if latest_msg is not None:
            msg = latest_msg
            # Extract position from homogeneous transform
            M = np.array(msg.O_T_EE).reshape((4, 4), order="F")
            pos = M[:3, 3]

            # Extract Cartesian velocity and acceleration (if available)
            # Cartesian velocity and acceleration
            v = np.array(msg.O_dP_EE_c)[:3] if hasattr(msg, "O_dP_EE_c") else [0, 0, 0]
            a = np.array(msg.O_ddP_EE_c)[:3] if hasattr(msg, "O_ddP_EE_c") else [0, 0, 0]

            # Relative time
            t = rospy.Time.now().to_sec() - start_time

            # Write to CSV
            csv_writer.writerow([
                round(t, 5),
                pos[0], pos[1], pos[2],
                v[0], v[1], v[2],
                a[0], a[1], a[2],
            ])
            csv_file.flush()

        rate.sleep()

    csv_file.close()
    rospy.loginfo(f"Recording stopped. File saved at: {filename}")


if __name__ == "__main__":
    try:
        logger()
    except rospy.ROSInterruptException:
        pass
