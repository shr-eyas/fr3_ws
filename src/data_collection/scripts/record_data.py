#!/usr/bin/env python3
# coding: utf-8
"""
FR3-right data recorder with two RealSense cameras.
ROS Noetic, default 30 Hz.
- Quaternions XYZW.
- O_T_EE column-major 16.
- Joint and gripper states saved as-is.
- Clean stop via ~stop (std_srvs/Trigger). No writes after close.
"""

import os, time, threading, argparse
import numpy as np, h5py, rospy, tf2_ros, tf
from sensor_msgs.msg import Image, CameraInfo, JointState
from franka_msgs.msg import FrankaState
from tf.transformations import quaternion_from_matrix, euler_from_matrix
from std_srvs.srv import Trigger, TriggerResponse
from cv_bridge import CvBridge

def ros_time_to_float(stamp): return stamp.secs + stamp.nsecs * 1e-9
def mat4_from_colmajor_16(O): return np.array(O, dtype=np.float64).reshape((4,4), order='F')
def pose_from_mat4(M): return M[:3,3].copy(), quaternion_from_matrix(M)  # (t, xyzw)
def rpy_from_mat4(M): r,p,y = euler_from_matrix(M, axes='sxyz'); return np.array([r,p,y], np.float64)
def wrap_pi(a): return (a + np.pi) % (2*np.pi) - np.pi

def ensure_ds(hf, path, shape, dtype, chunks=True, maxshape=None, compression="lzf"):
    if maxshape is None: maxshape = (None,) + tuple(shape[1:])
    if path in hf: return hf[path]
    return hf.create_dataset(path, shape=shape, maxshape=maxshape, dtype=dtype, chunks=chunks, compression=compression)

class Recorder:
    def __init__(self, out_path, hz=30.0):
        self.dt = 1.0/float(hz)
        self.out_path = out_path
        self.bridge = CvBridge()
        self.mutex = threading.Lock()
        self.stop_evt = threading.Event()
        self.ready_evt = threading.Event()  # set after first valid sample
        self.running = False

        # state
        self.arm_js = None
        self.gripper_js = None
        self.franka = None
        self.cam_infos = {"hand":{"color":None,"depth":None},"ground":{"color":None,"depth":None}}
        self.images    = {"hand":{"color":None,"depth":None},"ground":{"color":None,"depth":None}}

        self.prev_t = None
        self.prev_rpy = None
        self.sample_idx = 0
        self.ds_inited = False

        # frames
        self.base_frame = "fr3_right_link0"
        self.hand_frame = "hand_cam_link"
        self.ground_frame = "ground_cam_link"

        # tf
        self.tfbuf = tf2_ros.Buffer(cache_time=rospy.Duration(10.0))
        self.tfl = tf2_ros.TransformListener(self.tfbuf)

        # hdf5 (opened once, closed once)
        self.hf = h5py.File(self.out_path, "w")
        meta = self.hf.create_group("meta")
        meta.attrs["ros_distro"] = "noetic"
        meta.attrs["start_time_unix"] = time.time()
        meta.attrs["base_frame"] = self.base_frame
        meta.attrs["quat_order"] = "xyzw"

        # subs
        rospy.Subscriber("/fr3_right/franka_state_controller/franka_states", FrankaState, self._cb_franka, queue_size=10)
        rospy.Subscriber("/fr3_right/franka_state_controller/joint_states", JointState, self._cb_arm, queue_size=20)
        rospy.Subscriber("/fr3_right/franka_gripper/joint_states", JointState, self._cb_grip, queue_size=10)

        for cam, prefix in (("hand","/hand_cam"), ("ground","/ground_cam")):
            rospy.Subscriber(f"{prefix}/color/camera_info",  CameraInfo, lambda m,c=cam: self._cb_ci(c,"color",m), queue_size=1)
            rospy.Subscriber(f"{prefix}/depth/camera_info",  CameraInfo, lambda m,c=cam: self._cb_ci(c,"depth",m), queue_size=1)
            rospy.Subscriber(f"{prefix}/color/image_raw",    Image,      lambda m,c=cam: self._cb_img(c,"color",m), queue_size=1, buff_size=2**24)
            rospy.Subscriber(f"{prefix}/depth/image_rect_raw", Image,    lambda m,c=cam: self._cb_img(c,"depth",m), queue_size=1, buff_size=2**24)

        # stop service
        rospy.Service("~stop", Trigger, self._srv_stop)

        # worker thread
        self.running = True
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

        rospy.on_shutdown(self._close)
        rospy.loginfo("Recorder initialized. Writing to: %s", self.out_path)

    # --------- callbacks (only set fields) ---------
    def _cb_franka(self, m):        self.franka = m
    def _cb_arm(self, m):           self.arm_js = m
    def _cb_grip(self, m):          self.gripper_js = m
    def _cb_ci(self, cam, stream, m): self.cam_infos[cam][stream] = m
    def _cb_img(self, cam, stream, m): self.images[cam][stream] = m

    # --------- graceful stop ---------
    def _srv_stop(self, _):
        self.stop_evt.set()
        # wait until file closed to ensure no HDF5 locks
        t0 = time.time()
        while self.running and (time.time() - t0) < 5.0:
            rospy.sleep(0.02)
        ok = not self.running
        return TriggerResponse(success=ok, message="stopped" if ok else "timeout")

    def _close(self):
        self.stop_evt.set()
        try:
            if self.worker.is_alive():
                self.worker.join(timeout=2.0)
        except Exception:
            pass
        # if still open, close here
        try:
            if self.hf:
                self.hf["meta"].attrs["end_time_unix"] = time.time()
                self.hf.flush(); self.hf.close()
        except Exception:
            pass
        self.running = False

    # --------- dataset init once shapes known ---------
    def _init_ds(self, hc, hd, gc, gd):
        if self.ds_inited: return
        cams = self.hf.create_group("cameras")
        for cam in ["hand","ground"]:
            g = cams.create_group(cam)
            for stream in ["color","depth"]:
                info = self.cam_infos[cam][stream]
                sg = g.create_group(stream)
                sg.create_dataset("K", data=np.array(info.K, np.float64).reshape(3,3))
                sg.create_dataset("D", data=np.array(info.D, np.float64))
                sg.create_dataset("R", data=np.array(info.R, np.float64).reshape(3,3))
                sg.create_dataset("P", data=np.array(info.P, np.float64).reshape(3,4))
                sg.attrs["distortion_model"] = info.distortion_model
                sg.attrs["frame_id"] = info.header.frame_id

        ensure_ds(self.hf,"samples/time",shape=(0,),dtype='f8')
        ensure_ds(self.hf,"samples/actions/ee_delta_rpy",shape=(0,6),dtype='f8')
        for k in ["position","velocity","effort"]:
            ensure_ds(self.hf,f"samples/actions/gripper/{k}",shape=(0,),dtype='f8')

        ensure_ds(self.hf,"samples/observations/ee/position",shape=(0,3),dtype='f8')
        ensure_ds(self.hf,"samples/observations/ee/quat_xyzw",shape=(0,4),dtype='f8')
        ensure_ds(self.hf,"samples/observations/ee/O_T_EE_colmajor16",shape=(0,16),dtype='f8')

        for k in ["position","velocity","effort"]:
            ensure_ds(self.hf,f"samples/observations/joint/{k}",shape=(0,7),dtype='f8')
        for k in ["position","velocity","effort"]:
            ensure_ds(self.hf,f"samples/observations/gripper/{k}",shape=(0,),dtype='f8')

        ensure_ds(self.hf,"samples/observations/images/hand/color",  shape=(0,)+hc, dtype='uint8')
        ensure_ds(self.hf,"samples/observations/images/hand/depth",  shape=(0,)+hd, dtype='uint16')
        ensure_ds(self.hf,"samples/observations/images/ground/color",shape=(0,)+gc, dtype='uint8')
        ensure_ds(self.hf,"samples/observations/images/ground/depth",shape=(0,)+gd, dtype='uint16')

        ensure_ds(self.hf,"samples/extrinsics/T_base_handcam",  shape=(0,4,4),dtype='f8')
        ensure_ds(self.hf,"samples/extrinsics/T_base_groundcam",shape=(0,4,4),dtype='f8')

        self.ds_inited = True
        self.hf.flush()

    # --------- main worker loop ---------
    def _run(self):
        rate = rospy.Rate(1.0/self.dt)
        while not rospy.is_shutdown() and not self.stop_evt.is_set():
            try:
                self._step()
                rate.sleep()
            except rospy.ROSInterruptException:
                break
            except Exception as e:
                rospy.logwarn_throttle(2.0, f"recorder step warning: {e}")
        # close file at end
        try:
            self.hf["meta"].attrs["end_time_unix"] = time.time()
            self.hf.flush(); self.hf.close()
        except Exception:
            pass
        self.running = False

    def _step(self):
        # snapshot required fields without holding a long lock
        frs = self.franka; arm = self.arm_js; grip = self.gripper_js
        ihc = self.images["hand"]["color"]; ihd = self.images["hand"]["depth"]
        igc = self.images["ground"]["color"]; igd = self.images["ground"]["depth"]
        chc = self.cam_infos["hand"]["color"]; chd = self.cam_infos["hand"]["depth"]
        cgc = self.cam_infos["ground"]["color"]; cgd = self.cam_infos["ground"]["depth"]

        if not (frs and arm and grip and ihc and ihd and igc and igd and chc and chd and cgc and cgd):
            return

        # images
        try:
            hc = self.bridge.imgmsg_to_cv2(ihc, "bgr8")[:, :, ::-1].copy()
            hd = self.bridge.imgmsg_to_cv2(ihd, "passthrough").copy()
            gc = self.bridge.imgmsg_to_cv2(igc, "bgr8")[:, :, ::-1].copy()
            gd = self.bridge.imgmsg_to_cv2(igd, "passthrough").copy()
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"cv_bridge conversion failed: {e}")
            return

        if not self.ds_inited:
            self._init_ds(hc.shape, hd.shape, gc.shape, gd.shape)
            self.ready_evt.set()

        # EEF
        O = np.array(frs.O_T_EE, np.float64)
        M = mat4_from_colmajor_16(O)
        t, q = pose_from_mat4(M)
        rpy = rpy_from_mat4(M)
        if self.prev_t is None:
            dxyz = np.zeros(3); drpy = np.zeros(3)
        else:
            dxyz = t - self.prev_t
            drpy = np.array([wrap_pi(rpy[i]-self.prev_rpy[i]) for i in range(3)], np.float64)
        self.prev_t, self.prev_rpy = t.copy(), rpy.copy()

        # joints and gripper
        apos = np.array(arm.position, np.float64)
        avel = np.array(arm.velocity, np.float64) if arm.velocity else np.zeros_like(apos)
        aeff = np.array(arm.effort,   np.float64) if arm.effort   else np.zeros_like(apos)
        def fit7(x):
            if x.size == 7: return x
            y = np.zeros(7, np.float64); n = min(7, x.size); y[:n] = x[:n]; return y
        apos7, avel7, aeff7 = fit7(apos), fit7(avel), fit7(aeff)

        gpos = float(grip.position[0]) if grip.position else 0.0
        gvel = float(grip.velocity[0]) if grip.velocity else 0.0
        geff = float(grip.effort[0])   if grip.effort   else 0.0

        # extrinsics
        def lookup(base, child):
            tr = self.tfbuf.lookup_transform(base, child, rospy.Time(0), rospy.Duration(0.05))
            t3 = tr.transform.translation; q4 = tr.transform.rotation
            M4 = tf.transformations.quaternion_matrix([q4.x, q4.y, q4.z, q4.w])
            M4[:3,3] = [t3.x, t3.y, t3.z]; return M4
        try:
            T_hand = lookup(self.base_frame, self.hand_frame)
            T_ground = lookup(self.base_frame, self.ground_frame)
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"TF lookup failed: {e}")
            return

        t_float = ros_time_to_float(frs.header.stamp) if frs.header.stamp else ros_time_to_float(rospy.Time.now())

        # HDF5 append (single place, under mutex, file is open)
        with self.mutex:
            idx = self.sample_idx; self.sample_idx += 1
            def append(p, v):
                ds = self.hf[p]; ds.resize((idx+1,) + ds.shape[1:]); ds[idx] = v
            append("samples/time", t_float)
            append("samples/actions/ee_delta_rpy", np.concatenate([dxyz, drpy]))
            append("samples/actions/gripper/position", gpos)
            append("samples/actions/gripper/velocity", gvel)
            append("samples/actions/gripper/effort",   geff)
            append("samples/observations/ee/position", t)
            append("samples/observations/ee/quat_xyzw", q)
            append("samples/observations/ee/O_T_EE_colmajor16", O)
            append("samples/observations/joint/position", apos7)
            append("samples/observations/joint/velocity", avel7)
            append("samples/observations/joint/effort",   aeff7)
            append("samples/observations/gripper/position", gpos)
            append("samples/observations/gripper/velocity", gvel)
            append("samples/observations/gripper/effort",   geff)
            append("samples/observations/images/hand/color",   hc)
            append("samples/observations/images/hand/depth",   hd.astype(np.uint16))
            append("samples/observations/images/ground/color", gc)
            append("samples/observations/images/ground/depth", gd.astype(np.uint16))
            append("samples/extrinsics/T_base_handcam",   T_hand)
            append("samples/extrinsics/T_base_groundcam", T_ground)
            if idx % 30 == 0:
                self.hf.flush()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--hz", type=float, default=30.0)
    args, _ = ap.parse_known_args()

    rospy.init_node("fr3_right_data_recorder", anonymous=False)
    rec = Recorder(args.out, hz=args.hz)
    rospy.spin()  # worker thread handles logging
    rec._close()

if __name__ == "__main__":
    main()
