#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import threading
import rospy
from std_msgs.msg import Bool
from cobot_pump_ros.srv import startPump, stopPump, checkItemAttached, dropItem

class FrankaButtonsToPump(object):
    """
    Map Franka controller buttons to a cobot vacuum pump:
      - CROSS  (rising edge) -> startPump(vacuum_strength, start_timeout_ms)
      - CIRCLE (rising edge) -> stopPump()

    Params (ROS ~private):
      ~circle_topic       (str)  default: /franka_buttons/circle
      ~cross_topic        (str)  default: /franka_buttons/cross
      ~debounce_ms        (int)  default: 120
      ~vacuum_strength    (int)  default: 300   # 10 * mBar units (e.g., 300 = 3 Bar)
      ~start_timeout_ms   (int)  default: 1500  # pump start timeout
      ~log_item_attached  (bool) default: False # optional: log attachment state after start/stop
    """
    def __init__(self):
        # --- Params ---
        self.debounce_ms      = rospy.get_param("~debounce_ms", 120)
        self.vacuum_strength  = rospy.get_param("~vacuum_strength", 300)
        self.start_timeout_ms = rospy.get_param("~start_timeout_ms", 1500)
        self.log_item_att     = rospy.get_param("~log_item_attached", False)

        circle_topic = rospy.get_param("~circle_topic", "/franka_buttons/circle")
        cross_topic  = rospy.get_param("~cross_topic",  "/franka_buttons/cross")

        # --- Services ---
        rospy.loginfo("Waiting for cobot pump services...")
        rospy.wait_for_service('startPump')
        rospy.wait_for_service('stopPump')
        self._start_pump = rospy.ServiceProxy('startPump', startPump)
        self._stop_pump  = rospy.ServiceProxy('stopPump',  stopPump)

        # Optional services (only used when ~log_item_attached=True)
        self._check_attached = None
        self._drop_item = None
        if self.log_item_att:
            try:
                rospy.wait_for_service('checkItemAttached', timeout=2.0)
                self._check_attached = rospy.ServiceProxy('checkItemAttached', checkItemAttached)
            except Exception:
                rospy.logwarn("checkItemAttached not available; continuing without it.")
            try:
                rospy.wait_for_service('dropItem', timeout=2.0)
                self._drop_item = rospy.ServiceProxy('dropItem', dropItem)
            except Exception:
                rospy.logwarn("dropItem not available; continuing without it.")

        rospy.loginfo("Pump services are ready.")

        # --- Button state / debounce ---
        self._last_circle = False
        self._last_cross  = False
        self._last_circle_ts = rospy.Time(0)
        self._last_cross_ts  = rospy.Time(0)

        # prevent overlapping service calls
        self._lock = threading.Lock()
        self._busy = False

        # --- Subscriptions ---
        rospy.Subscriber(circle_topic, Bool, self._on_circle, queue_size=1)
        rospy.Subscriber(cross_topic,  Bool, self._on_cross,  queue_size=1)

        rospy.loginfo("FrankaButtonsToPump ready. CROSS→startPump, CIRCLE→stopPump. Debounce=%dms", self.debounce_ms)

    # ---------- Button callbacks + debounce ----------
    def _debounced_rising(self, now, last_state, last_ts):
        """Return True on rising edge subject to debounce window."""
        if not last_state:  # previously False
            if (now - last_ts).to_sec() * 1000.0 >= self.debounce_ms:
                return True
        return False

    def _on_circle(self, msg):
        now = rospy.Time.now()
        if msg.data and self._debounced_rising(now, self._last_circle, self._last_circle_ts):
            self._do_stop()
            self._last_circle_ts = now
        self._last_circle = msg.data

    def _on_cross(self, msg):
        now = rospy.Time.now()
        if msg.data and self._debounced_rising(now, self._last_cross, self._last_cross_ts):
            self._do_start()
            self._last_cross_ts = now
        self._last_cross = msg.data

    # ---------- Actions ----------
    def _do_start(self):
        with self._lock:
            if self._busy:
                rospy.loginfo("Pump busy; ignoring start request.")
                return
            self._busy = True
        try:
            rospy.loginfo("Starting pump: strength=%d, timeout=%dms",
                          self.vacuum_strength, self.start_timeout_ms)
            resp = self._start_pump(self.vacuum_strength, self.start_timeout_ms)
            rospy.loginfo("startPump -> vacuumSuccess=%s", getattr(resp, "vacuumSuccess", "n/a"))
            if self.log_item_att and self._check_attached:
                try:
                    att = self._check_attached()
                    rospy.loginfo("Item attached: %s", getattr(att, "itemAttached", "n/a"))
                except Exception as e:
                    rospy.logwarn("checkItemAttached failed after start: %s", e)
        except Exception as e:
            rospy.logerr("startPump call failed: %s", e)
        finally:
            with self._lock:
                self._busy = False

    def _do_stop(self):
        with self._lock:
            if self._busy:
                rospy.loginfo("Pump busy; ignoring stop request.")
                return
            self._busy = True
        try:
            rospy.loginfo("Stopping pump…")
            resp = self._stop_pump()
            rospy.loginfo("stopPump -> vacuumSuccess=%s", getattr(resp, "vacuumSuccess", "n/a"))
            if self.log_item_att and self._check_attached:
                try:
                    att = self._check_attached()
                    rospy.loginfo("Item attached after stop: %s", getattr(att, "itemAttached", "n/a"))
                except Exception as e:
                    rospy.logwarn("checkItemAttached failed after stop: %s", e)
        except Exception as e:
            rospy.logerr("stopPump call failed: %s", e)
        finally:
            with self._lock:
                self._busy = False


def main():
    rospy.init_node("map_franka_pump")
    FrankaButtonsToPump()
    rospy.spin()

if __name__ == "__main__":
    main()
