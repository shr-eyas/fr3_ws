#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
import actionlib
import threading
from std_msgs.msg import Bool
from franka_gripper.msg import (
    GraspAction, GraspGoal, GraspEpsilon,
    MoveAction, MoveGoal
)

class DualFrankaGripperMapper(object):
    def __init__(self):
        # Params (meters, m/s, N)
        self.close_width = rospy.get_param("~close_width", 0.02)
        self.open_width  = rospy.get_param("~open_width",  0.08)
        self.speed       = rospy.get_param("~speed",       0.1)
        self.force       = rospy.get_param("~force",       40.0)
        self.eps_inner   = rospy.get_param("~epsilon_inner", 0.005)
        self.eps_outer   = rospy.get_param("~epsilon_outer", 0.005)

        # Debounce (ms): ignore re-triggers if the last rising edge was too recent
        self.debounce_ms = rospy.get_param("~debounce_ms", 120)

        left_ns  = rospy.get_param("~left_ns",  "/fr3_left/franka_gripper")
        right_ns = rospy.get_param("~right_ns", "/fr3_right/franka_gripper")

        # Action clients
        self.left_grasp  = actionlib.SimpleActionClient(left_ns  + "/grasp", GraspAction)
        self.right_grasp = actionlib.SimpleActionClient(right_ns + "/grasp", GraspAction)
        self.left_move   = actionlib.SimpleActionClient(left_ns  + "/move",  MoveAction)
        self.right_move  = actionlib.SimpleActionClient(right_ns + "/move",  MoveAction)

        rospy.loginfo("Waiting for gripper action servers…")
        for c in [self.left_grasp, self.right_grasp, self.left_move, self.right_move]:
            c.wait_for_server()
        rospy.loginfo("Gripper action servers are up.")

        # Edge state + debounce bookkeeping
        self._last_circle = False
        self._last_cross  = False
        self._last_circle_ts = rospy.Time(0)
        self._last_cross_ts  = rospy.Time(0)

        # Execution state
        self._lock = threading.Lock()
        self._busy = False               # an action is running now
        self._pending = None             # "open" or "close" queued while busy

        # Button topics
        circle_topic = rospy.get_param("~circle_topic", "/franka_buttons/circle")
        cross_topic  = rospy.get_param("~cross_topic",  "/franka_buttons/cross")
        rospy.Subscriber(circle_topic, Bool, self._on_circle, queue_size=1)
        rospy.Subscriber(cross_topic,  Bool, self._on_cross,  queue_size=1)

        rospy.loginfo("Ready. circle→CLOSE(%.3fm), cross→OPEN(%.3fm). Debounce=%dms",
                      self.close_width, self.open_width, self.debounce_ms)

    # ---------------- Button Callbacks ----------------
    def _debounced_rising(self, now, last_state, last_ts):
        if not last_state:  # was False
            if (now - last_ts).to_sec() * 1000.0 >= self.debounce_ms:
                return True
        return False

    def _on_circle(self, msg):
        now = rospy.Time.now()
        if msg.data and self._debounced_rising(now, self._last_circle, self._last_circle_ts):
            self._trigger("close")
            self._last_circle_ts = now
        self._last_circle = msg.data

    def _on_cross(self, msg):
        now = rospy.Time.now()
        if msg.data and self._debounced_rising(now, self._last_cross, self._last_cross_ts):
            self._trigger("open")
            self._last_cross_ts = now
        self._last_cross = msg.data

    # ---------------- Dispatch / State ----------------
    def _trigger(self, cmd):
        with self._lock:
            if self._busy:
                # replace pending with the most recent intent
                self._pending = cmd
                rospy.loginfo("Gripper busy; queued '%s'", cmd)
                return
            self._busy = True

        rospy.loginfo("Executing '%s' on both grippers", cmd)
        if cmd == "close":
            self._do_close()
        else:
            self._do_open()

    def _finish_and_maybe_run_pending(self):
        with self._lock:
            self._busy = False
            next_cmd = self._pending
            self._pending = None
        if next_cmd:
            rospy.loginfo("Running queued '%s'", next_cmd)
            self._trigger(next_cmd)

    # ---------------- Gripper Commands ----------------
    def _do_close(self):
        goal = GraspGoal()
        goal.width = self.close_width
        goal.speed = self.speed
        goal.force = self.force
        goal.epsilon = GraspEpsilon(inner=self.eps_inner, outer=self.eps_outer)

        self.left_grasp.send_goal(goal)
        self.right_grasp.send_goal(goal)

        left_ok  = self.left_grasp.wait_for_result(rospy.Duration(5.0))
        right_ok = self.right_grasp.wait_for_result(rospy.Duration(5.0))
        if not (left_ok and right_ok):
            rospy.logwarn("Close: timeout waiting for results")

        try:
            l_res = self.left_grasp.get_result()
            r_res = self.right_grasp.get_result()
            rospy.loginfo("Close results: left=%s right=%s",
                          getattr(l_res, "success", "n/a"),
                          getattr(r_res, "success", "n/a"))
        except Exception as e:
            rospy.logwarn("Close: could not fetch results: %s", e)

        self._finish_and_maybe_run_pending()

    def _do_open(self):
        goal = MoveGoal()
        goal.width = self.open_width
        goal.speed = self.speed

        self.left_move.send_goal(goal)
        self.right_move.send_goal(goal)

        left_ok  = self.left_move.wait_for_result(rospy.Duration(5.0))
        right_ok = self.right_move.wait_for_result(rospy.Duration(5.0))
        if not (left_ok and right_ok):
            rospy.logwarn("Open: timeout waiting for results")

        try:
            l_res = self.left_move.get_result()
            r_res = self.right_move.get_result()
            rospy.loginfo("Open results: left=%s right=%s",
                          getattr(l_res, "success", "n/a"),
                          getattr(r_res, "success", "n/a"))
        except Exception as e:
            rospy.logwarn("Open: could not fetch results: %s", e)

        self._finish_and_maybe_run_pending()

def main():
    rospy.init_node("map_franka_hand")
    DualFrankaGripperMapper()
    rospy.spin()

if __name__ == "__main__":
    main()