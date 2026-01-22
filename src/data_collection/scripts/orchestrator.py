#!/usr/bin/env python3
# ROS Noetic
import os, sys, time, glob, threading, tty, termios, subprocess, select
import numpy as np
import rospy
from sensor_msgs.msg import JointState
from controller_manager_msgs.srv import LoadController, UnloadController, SwitchController, ListControllers
from std_srvs.srv import SetBool, SetBoolResponse, Trigger

PKG = "data_collection"
REC = "record_data.py"

def ts(): return time.strftime("%Y%m%d_%H%M%S")

class ArmCtrl:
    def __init__(self, ns, teleop_ctrl, home_ctrl, tol_rad, stable_ms):
        self.ns = ns.rstrip("/")
        self.teleop = teleop_ctrl
        self.home   = home_ctrl
        self.tol = float(tol_rad)
        self.stable_ms = int(stable_ms)
        self.q = None

        rospy.Subscriber(f"{self.ns}/joint_states", JointState, self._cb_js, queue_size=20)
        self._load   = rospy.ServiceProxy(f"{self.ns}/controller_manager/load_controller",   LoadController)
        self._unload = rospy.ServiceProxy(f"{self.ns}/controller_manager/unload_controller", UnloadController)
        self._switch = rospy.ServiceProxy(f"{self.ns}/controller_manager/switch_controller", SwitchController)
        self._list   = rospy.ServiceProxy(f"{self.ns}/controller_manager/list_controllers",  ListControllers)

        self.home_q = rospy.get_param(f"{self.ns}/{self.home}/home_positions", None)
        if not self.home_q or len(self.home_q) != 7:
            raise RuntimeError(f"{self.ns}: need 7-element {self.home}/home_positions")
        self.move_duration = float(rospy.get_param(f"{self.ns}/{self.home}/move_duration", 3.0))

    def _cb_js(self, msg):
        if len(msg.position) >= 7:
            self.q = np.array(msg.position[:7], dtype=float)

    def _states(self):
        try: return {c.name: c.state for c in self._list().controller}
        except Exception: return {}

    def ensure_loaded_once(self, name):
        if name in self._states(): return True
        try: return bool(self._load(name).ok)
        except Exception: return False

    def switch_safe(self, start, stop):
        start = [s for s in start if s]
        stop  = [s for s in stop if s and s not in start]
        if not start and not stop: return True
        try:
            self._switch(start_controllers=start, stop_controllers=stop, strictness=1, start_asap=False, timeout=0.0)
            return True
        except Exception:
            return False

    def wait_home(self, timeout=None):
        if timeout is None: timeout = max(6.0, self.move_duration + 2.0)
        tgt = np.array(self.home_q, dtype=float); r = rospy.Rate(200)
        t0 = time.time(); ok_since = None
        while not rospy.is_shutdown():
            if (time.time()-t0) > timeout: return False
            if self.q is not None:
                err = np.max(np.abs(self.q - tgt))
                if err <= self.tol:
                    if ok_since is None: ok_since = time.time()
                    if (time.time()-ok_since)*1000.0 >= self.stable_ms: return True
                else:
                    ok_since = None
            r.sleep()

    def go_home(self):
        if not self.ensure_loaded_once(self.home):
            raise RuntimeError(f"{self.ns}: load {self.home} failed")
        states = self._states()
        stop = [self.teleop] if states.get(self.teleop) == "running" else []
        self.switch_safe([self.home], stop)
        ok = self.wait_home()
        states = self._states()
        start = [self.teleop] if self.teleop in states else []
        self.switch_safe(start, [self.home])
        return ok


class Orchestrator:
    def __init__(self):
        pkg_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
        self.data_dir = rospy.get_param("~out_dir", os.path.join(pkg_dir, "data"))
        os.makedirs(self.data_dir, exist_ok=True)

        self.hz = float(rospy.get_param("~hz", 30.0))
        self.left_ns   = rospy.get_param("~left_ns",  "/fr3_left")
        self.right_ns  = rospy.get_param("~right_ns", "/fr3_right")
        self.left_tele = rospy.get_param("~left_teleop",  "grav_comp")
        self.right_tele= rospy.get_param("~right_teleop", "mirror_impedance")
        self.home_ctrl = rospy.get_param("~home_ctrl", "move_to_start_controller")
        self.tol_rad   = float(rospy.get_param("~tol_rad", 0.00872665))
        self.stable_ms = int(rospy.get_param("~stable_ms", 200))

        self.left  = ArmCtrl(self.left_ns,  self.left_tele,  self.home_ctrl, self.tol_rad, self.stable_ms)
        self.right = ArmCtrl(self.right_ns, self.right_tele, self.home_ctrl, self.tol_rad, self.stable_ms)

        self.s_idx = self._next_idx("success_demo_")
        self.f_idx = self._next_idx("failure_demo_")

        self.rec_proc = None
        self.rec_name = "fr3_right_data_recorder"
        self.tmp_path = None

        self._rec_lock = threading.Lock()

        rospy.Service("~end_trial", SetBool, self._srv_end_trial)

        self.key = None
        if sys.stdin.isatty(): threading.Thread(target=self._stdin_keys, daemon=True).start()
        else:                   threading.Thread(target=self._tty_keys,   daemon=True).start()

        rospy.loginfo("Idle. Keys: 'h'→home, 'b'→begin, 's'→save-success, 'f'→save-failure.")
        rospy.Timer(rospy.Duration(0.05), self._loop)

    # filenames
    def _next_idx(self, prefix):
        mx = 0
        for p in glob.glob(os.path.join(self.data_dir, f"{prefix}*.hdf5")):
            try: mx = max(mx, int(os.path.splitext(os.path.basename(p))[0].split("_")[-1]))
            except Exception: pass
        return mx + 1

    # keys
    def _stdin_keys(self):
        fd = sys.stdin.fileno(); old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while not rospy.is_shutdown():
                r,_,_ = select.select([fd], [], [], 0.1)
                if r:
                    ch = os.read(fd,1).decode('utf-8','ignore').lower()
                    if ch in ('h','b','s','f'):
                        self.key = ch
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    def _tty_keys(self):
        try: fd = os.open("/dev/tty", os.O_RDONLY)
        except Exception:
            rospy.logwarn("No TTY. Use: rosservice call /orchestrator/end_trial 'data: true|false' or press keys in TTY.")
            return
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while not rospy.is_shutdown():
                r,_,_ = select.select([fd], [], [], 0.1)
                if r:
                    ch = os.read(fd,1).decode('utf-8','ignore').lower()
                    if ch in ('h','b','s','f'):
                        self.key = ch
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old); os.close(fd)

    # recorder
    def _is_recording(self):
        return self.rec_proc and self.rec_proc.poll() is None

    def _start_recorder(self):
        with self._rec_lock:
            if self._is_recording():
                rospy.loginfo("Ignored: already recording.")
                return
            self.tmp_path = f"/tmp/fr3_episode_{ts()}_{os.getpid()}.hdf5"
            cmd = ["rosrun", PKG, REC, "--out", self.tmp_path, "--hz", str(self.hz), "__name:=" + self.rec_name]
            self.rec_proc = subprocess.Popen(cmd)
            rospy.loginfo(f"[b] Begin: recording -> {self.tmp_path}")
            # wait for stop service to come up
            for _ in range(120):
                try:
                    rospy.wait_for_service(f"/{self.rec_name}/stop", timeout=0.1)
                    break
                except Exception:
                    if self.rec_proc.poll() is not None: break

    def _stop_recorder(self):
        with self._rec_lock:
            if not self._is_recording():
                rospy.loginfo("Ignored: not recording.")
                return
            try:
                stop = rospy.ServiceProxy(f"/{self.rec_name}/stop", Trigger)
                stop.call()
            except Exception:
                pass
            try:
                self.rec_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.rec_proc.terminate()
                try: self.rec_proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired: self.rec_proc.kill()
            self.rec_proc = None

    def _finalize_file(self, success):
        if not (self.tmp_path and os.path.isfile(self.tmp_path)):
            rospy.logwarn("Nothing to save: temp file not found.")
            return
        tgt = os.path.join(self.data_dir, f"{'success' if success else 'failure'}_demo_{self.s_idx if success else self.f_idx}.hdf5")
        if success: self.s_idx += 1
        else:       self.f_idx += 1
        try:
            os.replace(self.tmp_path, tgt)
            rospy.loginfo(f"[{'s' if success else 'f'}] Saved -> {tgt}")
        except Exception as e:
            rospy.logerr(f"Rename failed: {e}")
        finally:
            if os.path.exists(self.tmp_path):
                try: os.remove(self.tmp_path)
                except Exception: pass
            self.tmp_path = None

    # explicit homing on 'h'
    def _home_both(self):
        rospy.loginfo("[h] Homing both arms...")
        ok = {"left": False, "right": False}
        def L():
            try: ok["left"]  = self.left.go_home()
            except Exception as e: rospy.logwarn(f"Left home error: {e}")
        def R():
            try: ok["right"] = self.right.go_home()
            except Exception as e: rospy.logwarn(f"Right home error: {e}")
        tl = threading.Thread(target=L); tr = threading.Thread(target=R)
        tl.start(); tr.start(); tl.join(); tr.join()
        rospy.loginfo(f"Homing done: left={ok['left']} right={ok['right']}. READY. Press 'b' to record.")

    # service: allow external s/f, but do not home
    def _srv_end_trial(self, req):
        if not self._is_recording():
            return SetBoolResponse(success=False, message="ignored: not recording")
        self._stop_recorder()
        self._finalize_file(bool(req.data))
        rospy.loginfo("Idle. Press 'b' to begin, 'h' to home.")
        return SetBoolResponse(success=True, message="ended")

    # loop
    def _loop(self, _):
        k = self.key
        self.key = None
        if k == 'h':
            self._home_both()
        elif k == 'b':
            self._start_recorder()
        elif k in ('s','f'):
            if not self._is_recording():
                rospy.loginfo(f"Ignored '{k}': not recording.")
            else:
                rospy.loginfo(f"[{k}] Ending trial...")
                self._stop_recorder()
                self._finalize_file(k == 's')
                rospy.loginfo("Idle. Press 'b' to begin, 'h' to home.")
        rospy.Timer(rospy.Duration(0.05), self._loop, oneshot=True)

    def shutdown(self):
        self._stop_recorder()
        if self.tmp_path and os.path.exists(self.tmp_path):
            try: os.remove(self.tmp_path)
            except Exception: pass

def main():
    rospy.init_node("orchestrator", anonymous=False)
    o = Orchestrator()
    rospy.on_shutdown(o.shutdown)
    rospy.spin()

if __name__ == "__main__":
    main()
