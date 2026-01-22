#!/usr/bin/env python3
import os
import numpy as np
import cv2
import pyrealsense2 as rs

# ===================== CONFIG =====================
WARP_W, WARP_H = 900, 700

N_LINE_POINTS = 10  # appended points (5..14)

# Ink detection (background subtraction)
DARK_DIFF_THRESH = 20
INK_MAX_GRAY = 190

# Glare suppression
GLARE_THRESH = 200
GLARE_DILATE = 11

# Noise filtering
MIN_COMPONENT_AREA = 150
MIN_INK_PIXELS = 120

# Fallback mode if you never press 'b'
DARK_OFFSET = 35

# Undistortion
UNDISTORT_ALPHA = 0.0

# Smoothing for display and saved points
SMOOTH_ALPHA = 0.35

# Label drawing
LABEL_SCALE = 0.50
LABEL_THICKNESS = 1
POINT_RADIUS = 3
LABEL_OFFSET_PX = 10

# Save paths
DATA_DIR = "/home/sophia/fr3_ws/src/policy_transport/data"
SOURCE_CSV = os.path.join(DATA_DIR, "source_keypoints.csv")
TARGET_CSV = os.path.join(DATA_DIR, "target_keypoints.csv")

# ===================== BOARD CORNERS IN WORLD/BASE (meters) =====================
# Must correspond to the SAME physical points you clicked: TL, TR, BL on the board plane.
P_TL = np.array([0.27978989, -0.17110860, 0.00939573], dtype=np.float64)
P_TR = np.array([0.29900677,  0.65430428, 0.00778296], dtype=np.float64)
P_BL = np.array([0.81188026, -0.17125197, 0.01128043], dtype=np.float64)

# ===================== GLOBAL STATE =====================
clicked_pts = []     # 4 board corners: TL, TR, BR, BL on UNDISTORTED image
H = None
bg_gray = None
preview_box_warped = None  # semantic ordered corners [1,2,3,4] clockwise in warped coords

# ---- Manual mode state (added) ----
manual_mode = False
manual_rect_pts_undist = []  # user-clicked rectangle corners on UNDISTORTED image (max 4)


# ===================== Mapping: warped (x,y) -> world XYZ =====================
def warpxy_to_worldXYZ(xy_warp):
    xy = np.asarray(xy_warp, dtype=np.float64).reshape(-1, 2)
    u = xy[:, 0] / (WARP_W - 1)
    v = xy[:, 1] / (WARP_H - 1)
    EX = (P_TR - P_TL)
    EY = (P_BL - P_TL)
    return P_TL[None, :] + u[:, None] * EX[None, :] + v[:, None] * EY[None, :]


# ===================== Geometry helpers =====================
def polygon_area_signed(pts):
    p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

def order_corners_clockwise(pts4):
    pts = np.asarray(pts4, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    order = np.argsort(ang)
    pts_sorted = pts[order]
    # force clockwise (in image coords y-down, clockwise tends to yield positive signed area)
    if polygon_area_signed(pts_sorted) < 0:
        pts_sorted = pts_sorted[::-1]
    return pts_sorted

def semantic_order_1_to_4_clockwise(pts4):
    """
    Return corners ordered as [1,2,3,4] clockwise using your semantic anchor logic.
    """
    P = order_corners_clockwise(pts4)

    lengths = np.array([np.linalg.norm(P[(i+1) % 4] - P[i]) for i in range(4)], dtype=np.float32)
    i_long = int(np.argmax(lengths))
    i_long2 = (i_long + 2) % 4

    a = P[i_long].copy()
    b = P[(i_long + 1) % 4].copy()
    if a[0] > b[0]:
        a, b = b, a
    dx = float(b[0] - a[0])
    dy = float(b[1] - a[1])

    # y down => dy>0 means visually clockwise tilt
    angle_deg = np.degrees(np.arctan2(dy, dx))

    def edge_mid(i):
        return 0.5 * (P[i] + P[(i+1) % 4])

    mid1 = edge_mid(i_long)
    mid2 = edge_mid(i_long2)
    horizontalish = abs(angle_deg) <= 45.0

    if horizontalish:
        # choose upper long edge; start = left endpoint
        j = i_long if mid1[1] <= mid2[1] else i_long2
        e0, e1 = P[j], P[(j + 1) % 4]
        start_pt = e0 if e0[0] <= e1[0] else e1
    else:
        if angle_deg >= 0:
            # clockwise tilt: choose right long edge; start = top endpoint
            j = i_long if mid1[0] >= mid2[0] else i_long2
            e0, e1 = P[j], P[(j + 1) % 4]
            start_pt = e0 if e0[1] <= e1[1] else e1
        else:
            # anticlockwise tilt: choose left long edge; start = bottom endpoint
            j = i_long if mid1[0] <= mid2[0] else i_long2
            e0, e1 = P[j], P[(j + 1) % 4]
            start_pt = e0 if e0[1] >= e1[1] else e1

    start_idx = int(np.argmin(np.linalg.norm(P - start_pt[None, :], axis=1)))
    return np.array([P[(start_idx + k) % 4] for k in range(4)], dtype=np.float32)

def sample_major_axis_centerline_pts(box_1234, n=N_LINE_POINTS):
    """
    Returns (n,2) points along the rectangle's major-axis centerline segment,
    oriented so the first sample starts on the same side as point #1.
    """
    pts = np.asarray(box_1234, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)

    # find the long edge among edges (1-2,2-3,3-4,4-1)
    edge_vecs = [pts[(i+1) % 4] - pts[i] for i in range(4)]
    edge_lens = np.array([np.linalg.norm(v) for v in edge_vecs], dtype=np.float32)
    i_long = int(np.argmax(edge_lens))

    d = edge_vecs[i_long].astype(np.float32)
    dn = float(np.linalg.norm(d))
    if dn < 1e-6:
        return None
    d /= dn  # unit direction along long side

    # orient d so that point #1 is on the "start" side (negative projection)
    p1 = pts[0]
    if float(np.dot(p1 - c, d)) > 0:
        d = -d

    # extent along d inside the rectangle
    ts = np.array([float(np.dot(p - c, d)) for p in pts], dtype=np.float32)
    tmin, tmax = float(ts.min()), float(ts.max())

    a = c + tmin * d
    b = c + tmax * d

    # n points inclusive endpoints along centerline
    s = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    return (a[None, :] + s * (b - a)[None, :]).astype(np.float32)


# ===================== Homography / warp =====================
def compute_homography_from_clicks(pts4):
    src = np.array(pts4, dtype=np.float32)
    dst = np.array([[0, 0], [WARP_W - 1, 0], [WARP_W - 1, WARP_H - 1], [0, WARP_H - 1]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)

def warp_board(frame_bgr, H_):
    return cv2.warpPerspective(frame_bgr, H_, (WARP_W, WARP_H))

def map_points_back(pts_xy, H_):
    Hinv = np.linalg.inv(H_)
    pts = np.asarray(pts_xy, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, Hinv).reshape(-1, 2)

def map_points_forward(pts_xy, H_):
    pts = np.asarray(pts_xy, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H_).reshape(-1, 2)


# ===================== Drawing =====================
def draw_click_ui(frame):
    for i, (x, y) in enumerate(clicked_pts):
        cv2.circle(frame, (x, y), 6, (0, 255, 255), -1)
        cv2.putText(frame, str(i + 1), (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    if len(clicked_pts) >= 2:
        for i in range(len(clicked_pts) - 1):
            cv2.line(frame, clicked_pts[i], clicked_pts[i + 1], (0, 255, 255), 2)
    if len(clicked_pts) == 4:
        cv2.line(frame, clicked_pts[3], clicked_pts[0], (0, 255, 255), 2)

def draw_numbered_points(img, pts_xy, start_index=1, color=(0, 255, 0)):
    pts = np.asarray(pts_xy, dtype=np.float32).reshape(-1, 2)
    c = pts.mean(axis=0) if len(pts) > 0 else np.array([0, 0], dtype=np.float32)

    for idx, p in enumerate(pts, start=start_index):
        v = p - c
        n = np.linalg.norm(v)
        if n < 1e-6:
            v = np.array([1.0, 0.0], dtype=np.float32)
            n = 1.0
        v = v / n
        lp = p + LABEL_OFFSET_PX * v

        cv2.circle(img, (int(p[0]), int(p[1])), POINT_RADIUS, color, -1)
        cv2.putText(img, str(idx), (int(lp[0]), int(lp[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, LABEL_SCALE, color, LABEL_THICKNESS)

def draw_poly(img, pts4, color=(0, 255, 0)):
    pts = np.asarray(pts4, dtype=np.float32).reshape(-1, 2).astype(np.int32)
    cv2.polylines(img, [pts], True, color, 2)


# ===================== Mask helpers =====================
def clean_components_by_area_and_brightness(bin_mask, gray_for_stats, min_area, max_mean_gray):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    out = np.zeros_like(bin_mask)
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        comp = (labels == i)
        mean_gray = float(gray_for_stats[comp].mean())
        if mean_gray > max_mean_gray:
            continue
        out[comp] = 255
    return out

def ink_mask(warped_bgr, bg_gray_=None):
    gray0 = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray0, (5, 5), 0)

    glare = (gray0 >= GLARE_THRESH).astype(np.uint8) * 255
    glare = cv2.dilate(glare, np.ones((GLARE_DILATE, GLARE_DILATE), np.uint8), iterations=1)

    if bg_gray_ is not None:
        diff_dark = cv2.subtract(bg_gray_, gray)
        th = (diff_dark > DARK_DIFF_THRESH).astype(np.uint8) * 255
        th[gray0 > INK_MAX_GRAY] = 0
    else:
        med = np.median(gray)
        t = max(0, int(med - DARK_OFFSET))
        th = (gray0 < t).astype(np.uint8) * 255

    th[glare > 0] = 0
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    th = cv2.dilate(th, np.ones((3, 3), np.uint8), iterations=1)
    th = clean_components_by_area_and_brightness(th, gray0,
                                                 min_area=MIN_COMPONENT_AREA,
                                                 max_mean_gray=INK_MAX_GRAY)
    return th

def tight_rotated_box_from_mask(bin_mask):
    pts = cv2.findNonZero(bin_mask)
    if pts is None or len(pts) < MIN_INK_PIXELS:
        return None
    rect = cv2.minAreaRect(pts)
    return cv2.boxPoints(rect).astype(np.float32)

def lock_realsense_auto_exposure(pipeline_obj):
    try:
        profile = pipeline_obj.get_active_profile()
        dev = profile.get_device()
        sensors = dev.query_sensors()
        for s in sensors:
            opts = s.get_supported_options()
            if rs.option.enable_auto_exposure in opts:
                s.set_option(rs.option.enable_auto_exposure, 0)
        print("[INFO] Auto-exposure disable attempted.")
    except Exception as e:
        print(f"[WARN] Could not disable auto-exposure (non-fatal): {e}")


# ===================== Mouse callback =====================
def on_mouse(event, x, y, flags, param):
    global clicked_pts, H, bg_gray, preview_box_warped
    global manual_mode, manual_rect_pts_undist

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    # Board corner selection (unchanged)
    if len(clicked_pts) < 4:
        clicked_pts.append((x, y))
        print(f"[INFO] Clicked {len(clicked_pts)}/4: ({x}, {y})")
        if len(clicked_pts) == 4:
            H = compute_homography_from_clicks(clicked_pts)
            bg_gray = None
            preview_box_warped = None
            manual_rect_pts_undist = []
            print("[INFO] Board set. Press 'b' with EMPTY board to capture background.")
        return

    # Manual rectangle selection (added)
    if manual_mode and H is not None:
        if len(manual_rect_pts_undist) < 4:
            manual_rect_pts_undist.append((x, y))
            print(f"[INFO] Manual rect click {len(manual_rect_pts_undist)}/4: ({x}, {y})")

            if len(manual_rect_pts_undist) == 4:
                pts_warp = map_points_forward(manual_rect_pts_undist, H)
                pts_warp = semantic_order_1_to_4_clockwise(pts_warp)
                preview_box_warped = pts_warp.astype(np.float32)
                print("[INFO] Manual rectangle set (points 1..4). Midline points 5..14 will be drawn as usual.")
        else:
            print("[INFO] Manual rect already has 4 points. Press 'e' to erase and re-click.")
    else:
        print("[INFO] Board corners already set. Press 'm' for manual rectangle mode, or 'c' to clear everything.")


# ===================== Save =====================
def save_xyz_csv(path, pts_warp_xy):
    os.makedirs(DATA_DIR, exist_ok=True)
    pts_warp_xy = np.asarray(pts_warp_xy, dtype=np.float32).reshape(-1, 2)
    xyz = warpxy_to_worldXYZ(pts_warp_xy)  # (N,3)
    np.savetxt(path, xyz, delimiter=",", header="x,y,z", comments="", fmt="%.9f")
    print(f"[INFO] Saved {xyz.shape[0]} world keypoints XYZ to: {path}")
    for i, p in enumerate(xyz, start=1):
        print(f"  {i:02d}: ({p[0]:.6f}, {p[1]:.6f}, {p[2]:.6f})")


# ===================== MAIN =====================
def main():
    global H, bg_gray, preview_box_warped, clicked_pts
    global manual_mode, manual_rect_pts_undist

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    profile = pipeline.start(config)

    color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
    intr = color_profile.get_intrinsics()

    K = np.array([[intr.fx, 0, intr.ppx],
                  [0, intr.fy, intr.ppy],
                  [0,       0,      1]], dtype=np.float32)
    dist = np.array(intr.coeffs, dtype=np.float32)

    w, h = intr.width, intr.height
    newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), UNDISTORT_ALPHA)
    map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, newK, (w, h), cv2.CV_16SC2)

    cv2.namedWindow("color_undistorted", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("color_undistorted", 1100, 800)
    cv2.setMouseCallback("color_undistorted", on_mouse)

    cv2.namedWindow("warped", cv2.WINDOW_NORMAL)
    cv2.namedWindow("ink_mask", cv2.WINDOW_NORMAL)

    total_points = 4 + N_LINE_POINTS
    print("[INFO] Workflow:")
    print("  1) Click board corners TL -> TR -> BR -> BL on UNDISTORTED feed")
    print("  2) Press 'b' with EMPTY board to capture background")
    print("  3) Draw, verify numbers 1..{} on screen".format(total_points))
    print("  4) Press 'f' to save SOURCE XYZ ({} points)".format(total_points))
    print("  5) Press 'g' to save TARGET XYZ ({} points)".format(total_points))
    print(f"[INFO] Saving to: {DATA_DIR}")
    print("Keys: b=background, f=save source, g=save target, c=clear, q=quit")
    print("Manual mode (added): m=toggle manual rectangle selection, e=erase ONLY manual rectangle points")

    try:
        while True:
            frames = pipeline.wait_for_frames()
            cf = frames.get_color_frame()
            if not cf:
                continue

            frame = np.asanyarray(cf.get_data())
            undist = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)
            draw_click_ui(undist)

            # Draw partial manual clicks (added, display only)
            if manual_mode and len(manual_rect_pts_undist) > 0:
                draw_numbered_points(undist, np.array(manual_rect_pts_undist, dtype=np.float32), start_index=1, color=(255, 0, 255))

            warped = None
            mask = None

            combined_pts_warp = None  # (14,2)

            if H is not None:
                warped = warp_board(undist, H)
                mask = ink_mask(warped, bg_gray_=bg_gray)

                # AUTO detection update only when NOT in manual mode (added behavior)
                if not manual_mode:
                    box = tight_rotated_box_from_mask(mask)
                    if box is not None:
                        box_1234 = semantic_order_1_to_4_clockwise(box)

                        if preview_box_warped is None or SMOOTH_ALPHA <= 0.0:
                            preview_box_warped = box_1234
                        else:
                            preview_box_warped = (SMOOTH_ALPHA * box_1234 +
                                                  (1.0 - SMOOTH_ALPHA) * preview_box_warped).astype(np.float32)

                if preview_box_warped is not None:
                    # line points 5..14
                    line_pts = sample_major_axis_centerline_pts(preview_box_warped, n=N_LINE_POINTS)
                    if line_pts is not None:
                        combined_pts_warp = np.vstack([preview_box_warped, line_pts]).astype(np.float32)
                    else:
                        combined_pts_warp = preview_box_warped.copy()

                    # draw on warped
                    draw_poly(warped, preview_box_warped, color=(0, 255, 0))
                    draw_numbered_points(warped, preview_box_warped, start_index=1, color=(0, 255, 0))
                    if line_pts is not None:
                        draw_numbered_points(warped, line_pts, start_index=5, color=(0, 255, 0))
                        cv2.line(warped,
                                 (int(line_pts[0, 0]), int(line_pts[0, 1])),
                                 (int(line_pts[-1, 0]), int(line_pts[-1, 1])),
                                 (0, 255, 0), 1)

                    # draw on undistorted
                    back_box = map_points_back(preview_box_warped, H)
                    draw_poly(undist, back_box, color=(0, 255, 0))
                    draw_numbered_points(undist, back_box, start_index=1, color=(0, 255, 0))

                    if line_pts is not None:
                        back_line = map_points_back(line_pts, H)
                        draw_numbered_points(undist, back_line, start_index=5, color=(0, 255, 0))
                        cv2.line(undist,
                                 (int(back_line[0, 0]), int(back_line[0, 1])),
                                 (int(back_line[-1, 0]), int(back_line[-1, 1])),
                                 (0, 255, 0), 1)

            cv2.imshow("color_undistorted", undist)
            if warped is not None:
                cv2.imshow("warped", warped)
            if mask is not None:
                cv2.imshow("ink_mask", mask)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:
                print("[INFO] Quit.")
                break

            elif key == ord('c'):
                clicked_pts = []
                H = None
                bg_gray = None
                preview_box_warped = None
                manual_mode = False
                manual_rect_pts_undist = []
                print("[INFO] Cleared. Click 4 board corners again (TL->TR->BR->BL).")

            elif key == ord('b'):
                if H is None:
                    print("[WARN] Need 4 corner clicks first.")
                else:
                    warped_now = warp_board(undist, H)
                    g0 = cv2.cvtColor(warped_now, cv2.COLOR_BGR2GRAY)
                    bg_gray = cv2.GaussianBlur(g0, (5, 5), 0)
                    print("[INFO] Captured empty-board background.")
                    lock_realsense_auto_exposure(pipeline)

            elif key == ord('f'):
                if combined_pts_warp is None or combined_pts_warp.shape[0] != (4 + N_LINE_POINTS):
                    print("[WARN] Keypoints not ready yet; cannot save SOURCE.")
                else:
                    save_xyz_csv(SOURCE_CSV, combined_pts_warp)

            elif key == ord('g'):
                if combined_pts_warp is None or combined_pts_warp.shape[0] != (4 + N_LINE_POINTS):
                    print("[WARN] Keypoints not ready yet; cannot save TARGET.")
                else:
                    save_xyz_csv(TARGET_CSV, combined_pts_warp)

            # ---- Manual mode keys (added) ----
            elif key == ord('m'):
                if H is None:
                    print("[WARN] Set board corners first (4 clicks) before using manual mode.")
                else:
                    manual_mode = not manual_mode
                    manual_rect_pts_undist = []
                    if manual_mode:
                        print("[INFO] Manual mode ON. Click 4 rectangle corners (any order). Press 'e' to erase manual points.")
                    else:
                        print("[INFO] Manual mode OFF. Auto detection resumes.")

            elif key == ord('e'):
                if manual_mode:
                    manual_rect_pts_undist = []
                    preview_box_warped = None
                    print("[INFO] Erased manual rectangle points (board corners/background remain). Click 4 corners again.")
                else:
                    print("[INFO] 'e' does nothing unless manual mode is ON (press 'm').")

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()



# #!/usr/bin/env python3
# import os
# import numpy as np
# import cv2
# import pyrealsense2 as rs

# # ===================== CONFIG =====================
# WARP_W, WARP_H = 900, 700

# N_LINE_POINTS = 10  # appended points (5..14)

# # Ink detection (background subtraction)
# DARK_DIFF_THRESH = 15
# INK_MAX_GRAY = 190

# # Glare suppression
# GLARE_THRESH = 200
# GLARE_DILATE = 11

# # Noise filtering
# MIN_COMPONENT_AREA = 150
# MIN_INK_PIXELS = 120

# # Fallback mode if you never press 'b'
# DARK_OFFSET = 35

# # Undistortion
# UNDISTORT_ALPHA = 0.0

# # Smoothing for display and saved points
# SMOOTH_ALPHA = 0.35

# # Label drawing
# LABEL_SCALE = 0.50
# LABEL_THICKNESS = 1
# POINT_RADIUS = 3
# LABEL_OFFSET_PX = 10

# # Save paths
# DATA_DIR = "/home/sophia/fr3_ws/src/policy_transport/data"
# SOURCE_CSV = os.path.join(DATA_DIR, "source_keypoints.csv")
# TARGET_CSV = os.path.join(DATA_DIR, "target_keypoints.csv")

# # ===================== BOARD CORNERS IN WORLD/BASE (meters) =====================
# # Must correspond to the SAME physical points you clicked: TL, TR, BL on the board plane.
# P_TL = np.array([0.27978989, -0.17110860, 0.00939573], dtype=np.float64)
# P_TR = np.array([0.29900677,  0.65430428, 0.00778296], dtype=np.float64)
# P_BL = np.array([0.81188026, -0.17125197, 0.01128043], dtype=np.float64)

# # ===================== GLOBAL STATE =====================
# clicked_pts = []     # 4 board corners: TL, TR, BR, BL on UNDISTORTED image
# H = None
# bg_gray = None
# preview_box_warped = None  # semantic ordered corners [1,2,3,4] clockwise in warped coords


# # ===================== Mapping: warped (x,y) -> world XYZ =====================
# def warpxy_to_worldXYZ(xy_warp):
#     xy = np.asarray(xy_warp, dtype=np.float64).reshape(-1, 2)
#     u = xy[:, 0] / (WARP_W - 1)
#     v = xy[:, 1] / (WARP_H - 1)
#     EX = (P_TR - P_TL)
#     EY = (P_BL - P_TL)
#     return P_TL[None, :] + u[:, None] * EX[None, :] + v[:, None] * EY[None, :]


# # ===================== Geometry helpers =====================
# def polygon_area_signed(pts):
#     p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
#     x, y = p[:, 0], p[:, 1]
#     return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

# def order_corners_clockwise(pts4):
#     pts = np.asarray(pts4, dtype=np.float32).reshape(4, 2)
#     c = pts.mean(axis=0)
#     ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
#     order = np.argsort(ang)
#     pts_sorted = pts[order]
#     # force clockwise (in image coords y-down, clockwise tends to yield positive signed area)
#     if polygon_area_signed(pts_sorted) < 0:
#         pts_sorted = pts_sorted[::-1]
#     return pts_sorted

# def semantic_order_1_to_4_clockwise(pts4):
#     """
#     Return corners ordered as [1,2,3,4] clockwise using your semantic anchor logic.
#     """
#     P = order_corners_clockwise(pts4)

#     lengths = np.array([np.linalg.norm(P[(i+1) % 4] - P[i]) for i in range(4)], dtype=np.float32)
#     i_long = int(np.argmax(lengths))
#     i_long2 = (i_long + 2) % 4

#     a = P[i_long].copy()
#     b = P[(i_long + 1) % 4].copy()
#     if a[0] > b[0]:
#         a, b = b, a
#     dx = float(b[0] - a[0])
#     dy = float(b[1] - a[1])

#     # y down => dy>0 means visually clockwise tilt
#     angle_deg = np.degrees(np.arctan2(dy, dx))

#     def edge_mid(i):
#         return 0.5 * (P[i] + P[(i+1) % 4])

#     mid1 = edge_mid(i_long)
#     mid2 = edge_mid(i_long2)
#     horizontalish = abs(angle_deg) <= 45.0

#     if horizontalish:
#         # choose upper long edge; start = left endpoint
#         j = i_long if mid1[1] <= mid2[1] else i_long2
#         e0, e1 = P[j], P[(j + 1) % 4]
#         start_pt = e0 if e0[0] <= e1[0] else e1
#     else:
#         if angle_deg >= 0:
#             # clockwise tilt: choose right long edge; start = top endpoint
#             j = i_long if mid1[0] >= mid2[0] else i_long2
#             e0, e1 = P[j], P[(j + 1) % 4]
#             start_pt = e0 if e0[1] <= e1[1] else e1
#         else:
#             # anticlockwise tilt: choose left long edge; start = bottom endpoint
#             j = i_long if mid1[0] <= mid2[0] else i_long2
#             e0, e1 = P[j], P[(j + 1) % 4]
#             start_pt = e0 if e0[1] >= e1[1] else e1

#     start_idx = int(np.argmin(np.linalg.norm(P - start_pt[None, :], axis=1)))
#     return np.array([P[(start_idx + k) % 4] for k in range(4)], dtype=np.float32)

# def sample_major_axis_centerline_pts(box_1234, n=N_LINE_POINTS):
#     """
#     Returns (n,2) points along the rectangle's major-axis centerline segment,
#     oriented so the first sample starts on the same side as point #1.
#     """
#     pts = np.asarray(box_1234, dtype=np.float32).reshape(4, 2)
#     c = pts.mean(axis=0)

#     # find the long edge among edges (1-2,2-3,3-4,4-1)
#     edge_vecs = [pts[(i+1) % 4] - pts[i] for i in range(4)]
#     edge_lens = np.array([np.linalg.norm(v) for v in edge_vecs], dtype=np.float32)
#     i_long = int(np.argmax(edge_lens))

#     d = edge_vecs[i_long].astype(np.float32)
#     dn = float(np.linalg.norm(d))
#     if dn < 1e-6:
#         return None
#     d /= dn  # unit direction along long side

#     # orient d so that point #1 is on the "start" side (negative projection)
#     p1 = pts[0]
#     if float(np.dot(p1 - c, d)) > 0:
#         d = -d

#     # extent along d inside the rectangle
#     ts = np.array([float(np.dot(p - c, d)) for p in pts], dtype=np.float32)
#     tmin, tmax = float(ts.min()), float(ts.max())

#     a = c + tmin * d
#     b = c + tmax * d

#     # n points inclusive endpoints along centerline
#     s = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
#     return (a[None, :] + s * (b - a)[None, :]).astype(np.float32)


# # ===================== Homography / warp =====================
# def compute_homography_from_clicks(pts4):
#     src = np.array(pts4, dtype=np.float32)
#     dst = np.array([[0, 0], [WARP_W - 1, 0], [WARP_W - 1, WARP_H - 1], [0, WARP_H - 1]], dtype=np.float32)
#     return cv2.getPerspectiveTransform(src, dst)

# def warp_board(frame_bgr, H_):
#     return cv2.warpPerspective(frame_bgr, H_, (WARP_W, WARP_H))

# def map_points_back(pts_xy, H_):
#     Hinv = np.linalg.inv(H_)
#     pts = np.asarray(pts_xy, dtype=np.float32).reshape(-1, 1, 2)
#     return cv2.perspectiveTransform(pts, Hinv).reshape(-1, 2)


# # ===================== Drawing =====================
# def draw_click_ui(frame):
#     for i, (x, y) in enumerate(clicked_pts):
#         cv2.circle(frame, (x, y), 6, (0, 255, 255), -1)
#         cv2.putText(frame, str(i + 1), (x + 8, y - 8),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
#     if len(clicked_pts) >= 2:
#         for i in range(len(clicked_pts) - 1):
#             cv2.line(frame, clicked_pts[i], clicked_pts[i + 1], (0, 255, 255), 2)
#     if len(clicked_pts) == 4:
#         cv2.line(frame, clicked_pts[3], clicked_pts[0], (0, 255, 255), 2)

# def draw_numbered_points(img, pts_xy, start_index=1, color=(0, 255, 0)):
#     pts = np.asarray(pts_xy, dtype=np.float32).reshape(-1, 2)
#     c = pts.mean(axis=0) if len(pts) > 0 else np.array([0, 0], dtype=np.float32)

#     for idx, p in enumerate(pts, start=start_index):
#         v = p - c
#         n = np.linalg.norm(v)
#         if n < 1e-6:
#             v = np.array([1.0, 0.0], dtype=np.float32)
#             n = 1.0
#         v = v / n
#         lp = p + LABEL_OFFSET_PX * v

#         cv2.circle(img, (int(p[0]), int(p[1])), POINT_RADIUS, color, -1)
#         cv2.putText(img, str(idx), (int(lp[0]), int(lp[1])),
#                     cv2.FONT_HERSHEY_SIMPLEX, LABEL_SCALE, color, LABEL_THICKNESS)

# def draw_poly(img, pts4, color=(0, 255, 0)):
#     pts = np.asarray(pts4, dtype=np.float32).reshape(-1, 2).astype(np.int32)
#     cv2.polylines(img, [pts], True, color, 2)


# # ===================== Mask helpers =====================
# def clean_components_by_area_and_brightness(bin_mask, gray_for_stats, min_area, max_mean_gray):
#     num, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
#     out = np.zeros_like(bin_mask)
#     for i in range(1, num):
#         area = stats[i, cv2.CC_STAT_AREA]
#         if area < min_area:
#             continue
#         comp = (labels == i)
#         mean_gray = float(gray_for_stats[comp].mean())
#         if mean_gray > max_mean_gray:
#             continue
#         out[comp] = 255
#     return out

# def ink_mask(warped_bgr, bg_gray_=None):
#     gray0 = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
#     gray = cv2.GaussianBlur(gray0, (5, 5), 0)

#     glare = (gray0 >= GLARE_THRESH).astype(np.uint8) * 255
#     glare = cv2.dilate(glare, np.ones((GLARE_DILATE, GLARE_DILATE), np.uint8), iterations=1)

#     if bg_gray_ is not None:
#         diff_dark = cv2.subtract(bg_gray_, gray)
#         th = (diff_dark > DARK_DIFF_THRESH).astype(np.uint8) * 255
#         th[gray0 > INK_MAX_GRAY] = 0
#     else:
#         med = np.median(gray)
#         t = max(0, int(med - DARK_OFFSET))
#         th = (gray0 < t).astype(np.uint8) * 255

#     th[glare > 0] = 0
#     th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
#     th = cv2.dilate(th, np.ones((3, 3), np.uint8), iterations=1)
#     th = clean_components_by_area_and_brightness(th, gray0,
#                                                  min_area=MIN_COMPONENT_AREA,
#                                                  max_mean_gray=INK_MAX_GRAY)
#     return th

# def tight_rotated_box_from_mask(bin_mask):
#     pts = cv2.findNonZero(bin_mask)
#     if pts is None or len(pts) < MIN_INK_PIXELS:
#         return None
#     rect = cv2.minAreaRect(pts)
#     return cv2.boxPoints(rect).astype(np.float32)

# def lock_realsense_auto_exposure(pipeline_obj):
#     try:
#         profile = pipeline_obj.get_active_profile()
#         dev = profile.get_device()
#         sensors = dev.query_sensors()
#         for s in sensors:
#             opts = s.get_supported_options()
#             if rs.option.enable_auto_exposure in opts:
#                 s.set_option(rs.option.enable_auto_exposure, 0)
#         print("[INFO] Auto-exposure disable attempted.")
#     except Exception as e:
#         print(f"[WARN] Could not disable auto-exposure (non-fatal): {e}")


# # ===================== Mouse callback =====================
# def on_mouse(event, x, y, flags, param):
#     global clicked_pts, H, bg_gray, preview_box_warped
#     if event == cv2.EVENT_LBUTTONDOWN:
#         if len(clicked_pts) < 4:
#             clicked_pts.append((x, y))
#             print(f"[INFO] Clicked {len(clicked_pts)}/4: ({x}, {y})")
#             if len(clicked_pts) == 4:
#                 H = compute_homography_from_clicks(clicked_pts)
#                 bg_gray = None
#                 preview_box_warped = None
#                 print("[INFO] Board set. Press 'b' with EMPTY board to capture background.")
#         else:
#             print("[INFO] Already have 4 points. Press 'c' to clear and reselect.")


# # ===================== Save =====================
# def save_xyz_csv(path, pts_warp_xy):
#     os.makedirs(DATA_DIR, exist_ok=True)
#     pts_warp_xy = np.asarray(pts_warp_xy, dtype=np.float32).reshape(-1, 2)
#     xyz = warpxy_to_worldXYZ(pts_warp_xy)  # (N,3)
#     np.savetxt(path, xyz, delimiter=",", header="x,y,z", comments="", fmt="%.9f")
#     print(f"[INFO] Saved {xyz.shape[0]} world keypoints XYZ to: {path}")
#     for i, p in enumerate(xyz, start=1):
#         print(f"  {i:02d}: ({p[0]:.6f}, {p[1]:.6f}, {p[2]:.6f})")


# # ===================== MAIN =====================
# def main():
#     global H, bg_gray, preview_box_warped, clicked_pts

#     pipeline = rs.pipeline()
#     config = rs.config()
#     config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
#     profile = pipeline.start(config)

#     color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
#     intr = color_profile.get_intrinsics()

#     K = np.array([[intr.fx, 0, intr.ppx],
#                   [0, intr.fy, intr.ppy],
#                   [0,       0,      1]], dtype=np.float32)
#     dist = np.array(intr.coeffs, dtype=np.float32)

#     w, h = intr.width, intr.height
#     newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), UNDISTORT_ALPHA)
#     map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, newK, (w, h), cv2.CV_16SC2)

#     cv2.namedWindow("color_undistorted", cv2.WINDOW_NORMAL)
#     cv2.resizeWindow("color_undistorted", 1100, 800)
#     cv2.setMouseCallback("color_undistorted", on_mouse)

#     cv2.namedWindow("warped", cv2.WINDOW_NORMAL)
#     cv2.namedWindow("ink_mask", cv2.WINDOW_NORMAL)

#     total_points = 4 + N_LINE_POINTS
#     print("[INFO] Workflow:")
#     print("  1) Click board corners TL -> TR -> BR -> BL on UNDISTORTED feed")
#     print("  2) Press 'b' with EMPTY board to capture background")
#     print("  3) Draw, verify numbers 1..{} on screen".format(total_points))
#     print("  4) Press 'f' to save SOURCE XYZ ({} points)".format(total_points))
#     print("  5) Press 'g' to save TARGET XYZ ({} points)".format(total_points))
#     print(f"[INFO] Saving to: {DATA_DIR}")
#     print("Keys: b=background, f=save source, g=save target, c=clear, q=quit")

#     try:
#         while True:
#             frames = pipeline.wait_for_frames()
#             cf = frames.get_color_frame()
#             if not cf:
#                 continue

#             frame = np.asanyarray(cf.get_data())
#             undist = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)
#             draw_click_ui(undist)

#             warped = None
#             mask = None

#             combined_pts_warp = None  # (14,2)
#             combined_pts_undist = None

#             if H is not None:
#                 warped = warp_board(undist, H)
#                 mask = ink_mask(warped, bg_gray_=bg_gray)

#                 box = tight_rotated_box_from_mask(mask)
#                 if box is not None:
#                     box_1234 = semantic_order_1_to_4_clockwise(box)

#                     if preview_box_warped is None or SMOOTH_ALPHA <= 0.0:
#                         preview_box_warped = box_1234
#                     else:
#                         preview_box_warped = (SMOOTH_ALPHA * box_1234 +
#                                               (1.0 - SMOOTH_ALPHA) * preview_box_warped).astype(np.float32)

#                 if preview_box_warped is not None:
#                     # line points 5..14
#                     line_pts = sample_major_axis_centerline_pts(preview_box_warped, n=N_LINE_POINTS)
#                     if line_pts is not None:
#                         combined_pts_warp = np.vstack([preview_box_warped, line_pts]).astype(np.float32)
#                     else:
#                         combined_pts_warp = preview_box_warped.copy()

#                     # draw on warped
#                     draw_poly(warped, preview_box_warped, color=(0, 255, 0))
#                     draw_numbered_points(warped, preview_box_warped, start_index=1, color=(0, 255, 0))
#                     if line_pts is not None:
#                         draw_numbered_points(warped, line_pts, start_index=5, color=(0, 255, 0))
#                         cv2.line(warped,
#                                  (int(line_pts[0, 0]), int(line_pts[0, 1])),
#                                  (int(line_pts[-1, 0]), int(line_pts[-1, 1])),
#                                  (0, 255, 0), 1)

#                     # draw on undistorted
#                     back_box = map_points_back(preview_box_warped, H)
#                     draw_poly(undist, back_box, color=(0, 255, 0))
#                     draw_numbered_points(undist, back_box, start_index=1, color=(0, 255, 0))

#                     if line_pts is not None:
#                         back_line = map_points_back(line_pts, H)
#                         draw_numbered_points(undist, back_line, start_index=5, color=(0, 255, 0))
#                         cv2.line(undist,
#                                  (int(back_line[0, 0]), int(back_line[0, 1])),
#                                  (int(back_line[-1, 0]), int(back_line[-1, 1])),
#                                  (0, 255, 0), 1)

#             cv2.imshow("color_undistorted", undist)
#             if warped is not None:
#                 cv2.imshow("warped", warped)
#             if mask is not None:
#                 cv2.imshow("ink_mask", mask)

#             key = cv2.waitKey(1) & 0xFF

#             if key == ord('q') or key == 27:
#                 print("[INFO] Quit.")
#                 break

#             elif key == ord('c'):
#                 clicked_pts = []
#                 H = None
#                 bg_gray = None
#                 preview_box_warped = None
#                 print("[INFO] Cleared. Click 4 board corners again (TL->TR->BR->BL).")

#             elif key == ord('b'):
#                 if H is None:
#                     print("[WARN] Need 4 corner clicks first.")
#                 else:
#                     warped_now = warp_board(undist, H)
#                     g0 = cv2.cvtColor(warped_now, cv2.COLOR_BGR2GRAY)
#                     bg_gray = cv2.GaussianBlur(g0, (5, 5), 0)
#                     print("[INFO] Captured empty-board background.")
#                     lock_realsense_auto_exposure(pipeline)

#             elif key == ord('f'):
#                 if combined_pts_warp is None or combined_pts_warp.shape[0] != (4 + N_LINE_POINTS):
#                     print("[WARN] Keypoints not ready yet; cannot save SOURCE.")
#                 else:
#                     save_xyz_csv(SOURCE_CSV, combined_pts_warp)

#             elif key == ord('g'):
#                 if combined_pts_warp is None or combined_pts_warp.shape[0] != (4 + N_LINE_POINTS):
#                     print("[WARN] Keypoints not ready yet; cannot save TARGET.")
#                 else:
#                     save_xyz_csv(TARGET_CSV, combined_pts_warp)

#     finally:
#         pipeline.stop()
#         cv2.destroyAllWindows()


# if __name__ == "__main__":
#     main()
























































# #!/usr/bin/env python3
# import os
# import numpy as np
# import cv2
# import pyrealsense2 as rs

# # ===================== CONFIG =====================
# WARP_W, WARP_H = 900, 700
# N_LINE_POINTS = 10  # points 5..14

# # ---------- Background subtraction ----------
# DARK_DIFF_THRESH = 15        # bg-current threshold
# RATIO_THRESH     = 1.10      # (bg+1)/(cur+1) threshold for multiplicative lighting changes
# INK_MAX_GRAY     = 170       # absolute cap: ignore anything brighter than this as "ink"

# # ---------- Glare suppression ----------
# GLARE_THRESH = 235
# GLARE_DILATE = 11

# # ---------- Morphology / filtering ----------
# MIN_COMPONENT_AREA = 60
# MIN_INK_PIXELS     = 140
# MAX_INK_AREA_RATIO = 0.35    # if mask covers >35% of warp => likely drift/shadow, ignore update

# # Fallback if you never press 'b'
# DARK_OFFSET = 35

# # Undistortion
# UNDISTORT_ALPHA = 0.0

# # Smoothing + stability
# SMOOTH_ALPHA = 0.35
# STABLE_FRAMES_REQUIRED = 3
# CENTER_JUMP_THRESH = 45.0
# ANGLE_JUMP_THRESH  = 40.0
# SIZE_JUMP_THRESH   = 120.0

# # Auto background refresh (after erase / lighting change)
# ENABLE_BG_REFRESH_WHEN_EMPTY = True
# EMPTY_AREA_RATIO = 0.001         # <0.1% ink => empty
# EMPTY_FRAMES_FOR_REFRESH = 25    # ~1 sec at 30 fps
# BG_REFRESH_ALPHA = 0.10          # background adapts speed when empty
# MIN_BOARD_VALID_RATIO = 0.90     # require most pixels valid-ish to refresh (prevents refreshing during chaos)

# # ---------- Drawing ----------
# LABEL_SCALE = 0.50
# LABEL_THICKNESS = 1
# POINT_RADIUS = 3
# LABEL_OFFSET_PX = 10

# # ---------- Save paths ----------
# DATA_DIR = "/home/sophia/fr3_ws/src/policy_transport/data"
# SOURCE_CSV = os.path.join(DATA_DIR, "source_keypoints.csv")
# TARGET_CSV = os.path.join(DATA_DIR, "target_keypoints.csv")

# # ===================== BOARD CORNERS IN WORLD/BASE (meters) =====================
# # Must correspond to the SAME physical points you clicked: TL, TR, BL on the board plane.
# P_TL = np.array([0.27978989, -0.17110860, 0.00939573], dtype=np.float64)
# P_TR = np.array([0.29900677,  0.65430428, 0.00778296], dtype=np.float64)
# P_BL = np.array([0.81188026, -0.17125197, 0.01128043], dtype=np.float64)

# # ===================== GLOBAL STATE =====================
# clicked_pts = []     # 4 board corners: TL, TR, BR, BL on UNDISTORTED image
# H = None

# bg_gray = None       # warped background gray-blur (uint8)
# bg_med  = None       # median(bg_gray) (float)
# empty_counter = 0    # consecutive empty-board frames

# preview_box_warped = None  # (4,2)
# stable_count = 0
# last_rect_params = None


# # ===================== Mapping: warped (x,y) -> world XYZ =====================
# def warpxy_to_worldXYZ(xy_warp):
#     xy = np.asarray(xy_warp, dtype=np.float64).reshape(-1, 2)
#     u = xy[:, 0] / (WARP_W - 1)
#     v = xy[:, 1] / (WARP_H - 1)
#     EX = (P_TR - P_TL)
#     EY = (P_BL - P_TL)
#     return P_TL[None, :] + u[:, None] * EX[None, :] + v[:, None] * EY[None, :]


# # ===================== Geometry helpers =====================
# def polygon_area_signed(pts):
#     p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
#     x, y = p[:, 0], p[:, 1]
#     return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

# def order_corners_clockwise(pts4):
#     pts = np.asarray(pts4, dtype=np.float32).reshape(4, 2)
#     c = pts.mean(axis=0)
#     ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
#     order = np.argsort(ang)
#     pts_sorted = pts[order]
#     if polygon_area_signed(pts_sorted) < 0:
#         pts_sorted = pts_sorted[::-1]
#     return pts_sorted

# def semantic_order_1_to_4_clockwise(pts4):
#     """
#     Return corners ordered as [1,2,3,4] clockwise using your semantic anchor logic.
#     """
#     P = order_corners_clockwise(pts4)

#     lengths = np.array([np.linalg.norm(P[(i+1) % 4] - P[i]) for i in range(4)], dtype=np.float32)
#     i_long = int(np.argmax(lengths))
#     i_long2 = (i_long + 2) % 4

#     a = P[i_long].copy()
#     b = P[(i_long + 1) % 4].copy()
#     if a[0] > b[0]:
#         a, b = b, a
#     dx = float(b[0] - a[0])
#     dy = float(b[1] - a[1])

#     angle_deg = np.degrees(np.arctan2(dy, dx))  # y down => dy>0 visually clockwise tilt

#     def edge_mid(i):
#         return 0.5 * (P[i] + P[(i+1) % 4])

#     mid1 = edge_mid(i_long)
#     mid2 = edge_mid(i_long2)
#     horizontalish = abs(angle_deg) <= 45.0

#     if horizontalish:
#         j = i_long if mid1[1] <= mid2[1] else i_long2  # upper long edge
#         e0, e1 = P[j], P[(j + 1) % 4]
#         start_pt = e0 if e0[0] <= e1[0] else e1        # left endpoint
#     else:
#         if angle_deg >= 0:
#             j = i_long if mid1[0] >= mid2[0] else i_long2  # right long edge
#             e0, e1 = P[j], P[(j + 1) % 4]
#             start_pt = e0 if e0[1] <= e1[1] else e1        # top endpoint
#         else:
#             j = i_long if mid1[0] <= mid2[0] else i_long2  # left long edge
#             e0, e1 = P[j], P[(j + 1) % 4]
#             start_pt = e0 if e0[1] >= e1[1] else e1        # bottom endpoint

#     start_idx = int(np.argmin(np.linalg.norm(P - start_pt[None, :], axis=1)))
#     return np.array([P[(start_idx + k) % 4] for k in range(4)], dtype=np.float32)

# def sample_major_axis_centerline_pts(box_1234, n=N_LINE_POINTS):
#     """
#     Returns (n,2) points along the rectangle's major-axis centerline segment,
#     oriented so first sample starts on the same side as point #1.
#     """
#     pts = np.asarray(box_1234, dtype=np.float32).reshape(4, 2)
#     c = pts.mean(axis=0)

#     edge_vecs = [pts[(i+1) % 4] - pts[i] for i in range(4)]
#     edge_lens = np.array([np.linalg.norm(v) for v in edge_vecs], dtype=np.float32)
#     i_long = int(np.argmax(edge_lens))

#     d = edge_vecs[i_long].astype(np.float32)
#     dn = float(np.linalg.norm(d))
#     if dn < 1e-6:
#         return None
#     d /= dn

#     p1 = pts[0]
#     if float(np.dot(p1 - c, d)) > 0:
#         d = -d

#     ts = np.array([float(np.dot(p - c, d)) for p in pts], dtype=np.float32)
#     tmin, tmax = float(ts.min()), float(ts.max())
#     a = c + tmin * d
#     b = c + tmax * d

#     s = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
#     return (a[None, :] + s * (b - a)[None, :]).astype(np.float32)

# def rect_params_from_box(box_pts):
#     rect = cv2.minAreaRect(np.asarray(box_pts, dtype=np.float32).reshape(-1, 1, 2))
#     (cx, cy), (w, h), ang = rect
#     return (float(cx), float(cy), float(w), float(h), float(ang))

# def rect_similar(r1, r2):
#     cx1, cy1, w1, h1, a1 = r1
#     cx2, cy2, w2, h2, a2 = r2
#     if np.hypot(cx1 - cx2, cy1 - cy2) > CENTER_JUMP_THRESH:
#         return False
#     if abs(w1 - w2) > SIZE_JUMP_THRESH or abs(h1 - h2) > SIZE_JUMP_THRESH:
#         return False
#     if abs(a1 - a2) > ANGLE_JUMP_THRESH:
#         return False
#     return True


# # ===================== Homography / warp =====================
# def compute_homography_from_clicks(pts4):
#     src = np.array(pts4, dtype=np.float32)
#     dst = np.array([[0, 0], [WARP_W - 1, 0], [WARP_W - 1, WARP_H - 1], [0, WARP_H - 1]], dtype=np.float32)
#     return cv2.getPerspectiveTransform(src, dst)

# def warp_board(frame_bgr, H_):
#     return cv2.warpPerspective(frame_bgr, H_, (WARP_W, WARP_H))

# def map_points_back(pts_xy, H_):
#     Hinv = np.linalg.inv(H_)
#     pts = np.asarray(pts_xy, dtype=np.float32).reshape(-1, 1, 2)
#     return cv2.perspectiveTransform(pts, Hinv).reshape(-1, 2)


# # ===================== Drawing =====================
# def draw_click_ui(frame):
#     for i, (x, y) in enumerate(clicked_pts):
#         cv2.circle(frame, (x, y), 6, (0, 255, 255), -1)
#         cv2.putText(frame, str(i + 1), (x + 8, y - 8),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
#     if len(clicked_pts) >= 2:
#         for i in range(len(clicked_pts) - 1):
#             cv2.line(frame, clicked_pts[i], clicked_pts[i + 1], (0, 255, 255), 2)
#     if len(clicked_pts) == 4:
#         cv2.line(frame, clicked_pts[3], clicked_pts[0], (0, 255, 255), 2)

# def draw_numbered_points(img, pts_xy, start_index=1, color=(0, 255, 0)):
#     pts = np.asarray(pts_xy, dtype=np.float32).reshape(-1, 2)
#     if len(pts) == 0:
#         return
#     c = pts.mean(axis=0)

#     for idx, p in enumerate(pts, start=start_index):
#         v = p - c
#         n = np.linalg.norm(v)
#         if n < 1e-6:
#             v = np.array([1.0, 0.0], dtype=np.float32)
#             n = 1.0
#         v = v / n
#         lp = p + LABEL_OFFSET_PX * v

#         cv2.circle(img, (int(p[0]), int(p[1])), POINT_RADIUS, color, -1)
#         cv2.putText(img, str(idx), (int(lp[0]), int(lp[1])),
#                     cv2.FONT_HERSHEY_SIMPLEX, LABEL_SCALE, color, LABEL_THICKNESS)

# def draw_poly(img, pts4, color=(0, 255, 0)):
#     pts = np.asarray(pts4, dtype=np.float32).reshape(-1, 2).astype(np.int32)
#     cv2.polylines(img, [pts], True, color, 2)


# # ===================== Mask helpers =====================
# def clean_components_by_area_and_brightness(bin_mask, gray_for_stats,
#                                             min_area=MIN_COMPONENT_AREA,
#                                             max_mean_gray=INK_MAX_GRAY):
#     num, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
#     out = np.zeros_like(bin_mask)
#     for i in range(1, num):
#         area = stats[i, cv2.CC_STAT_AREA]
#         if area < min_area:
#             continue
#         comp = (labels == i)
#         mean_gray = float(gray_for_stats[comp].mean())
#         if mean_gray > max_mean_gray:
#             continue
#         out[comp] = 255
#     return out

# def area_ratio(mask):
#     return float(cv2.countNonZero(mask)) / float(WARP_W * WARP_H)

# def compute_ink_mask(warped_bgr):
#     """
#     Robust to exposure drift + shadows:
#       - glare removal
#       - median alignment (bg_med - cur_med)
#       - ratio test (bg/cur) for multiplicative lighting changes
#       - morphological close->open
#       - component filtering
#       - auto background refresh when empty
#     """
#     global bg_gray, bg_med, empty_counter

#     gray0 = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
#     gray_blur = cv2.GaussianBlur(gray0, (5, 5), 0)

#     # Glare
#     glare = (gray0 >= GLARE_THRESH).astype(np.uint8) * 255
#     glare = cv2.dilate(glare, np.ones((GLARE_DILATE, GLARE_DILATE), np.uint8), iterations=1)

#     if bg_gray is None:
#         med = float(np.median(gray_blur))
#         t = max(0, int(med - DARK_OFFSET))
#         ink = (gray0 < t).astype(np.uint8) * 255
#         ink[glare > 0] = 0
#         ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
#         return ink, gray0, gray_blur

#     # --- Median align current to background to undo exposure drift ---
#     cur_med = float(np.median(gray_blur))
#     shift = float(bg_med - cur_med)
#     aligned = np.clip(gray_blur.astype(np.float32) + shift, 0, 255).astype(np.uint8)

#     # --- Two tests: diff and ratio ---
#     diff_dark = cv2.subtract(bg_gray, aligned)  # positive only
#     diff_mask = (diff_dark > DARK_DIFF_THRESH)

#     # ratio = (bg+1)/(cur+1) > thresh  => cur significantly darker than bg
#     bg_f = bg_gray.astype(np.float32) + 1.0
#     cur_f = aligned.astype(np.float32) + 1.0
#     ratio = bg_f / cur_f
#     ratio_mask = (ratio > RATIO_THRESH)

#     ink = (diff_mask | ratio_mask).astype(np.uint8) * 255

#     # absolute brightness gate (kills “board went a bit darker” inflation)
#     ink[gray0 > INK_MAX_GRAY] = 0

#     # remove glare
#     ink[glare > 0] = 0

#     # connect strokes then clean noise
#     ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)
#     ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
#     ink = cv2.dilate(ink, np.ones((3, 3), np.uint8), iterations=1)

#     ink = clean_components_by_area_and_brightness(ink, gray0, MIN_COMPONENT_AREA, INK_MAX_GRAY)

#     # --- Auto-refresh background when the board is empty ---
#     if ENABLE_BG_REFRESH_WHEN_EMPTY:
#         ar = area_ratio(ink)
#         valid_ratio = float(np.count_nonzero(gray_blur > 0)) / float(WARP_W * WARP_H)
#         if ar < EMPTY_AREA_RATIO and valid_ratio > MIN_BOARD_VALID_RATIO:
#             empty_counter += 1
#             if empty_counter >= EMPTY_FRAMES_FOR_REFRESH:
#                 bg_gray = cv2.addWeighted(bg_gray, 1.0 - BG_REFRESH_ALPHA, gray_blur, BG_REFRESH_ALPHA, 0.0)
#                 bg_med = float(np.median(bg_gray))
#         else:
#             empty_counter = 0

#     return ink, gray0, gray_blur

# def tight_rotated_box_from_mask(bin_mask):
#     pts = cv2.findNonZero(bin_mask)
#     if pts is None or len(pts) < MIN_INK_PIXELS:
#         return None
#     rect = cv2.minAreaRect(pts)
#     box = cv2.boxPoints(rect).astype(np.float32)
#     return box


# # ===================== RealSense AE/AWB freeze =====================
# def freeze_realsense_ae_awb(pipeline_obj):
#     """
#     Best-effort:
#       - read current exposure / white balance
#       - disable auto
#       - set manual values to what auto had converged to
#     """
#     try:
#         profile = pipeline_obj.get_active_profile()
#         dev = profile.get_device()
#         sensors = dev.query_sensors()

#         for s in sensors:
#             opts = s.get_supported_options()

#             # exposure
#             if rs.option.enable_auto_exposure in opts:
#                 exp_val = None
#                 gain_val = None
#                 if rs.option.exposure in opts:
#                     exp_val = s.get_option(rs.option.exposure)
#                 if rs.option.gain in opts:
#                     gain_val = s.get_option(rs.option.gain)

#                 # disable auto, then re-apply current values as manual
#                 s.set_option(rs.option.enable_auto_exposure, 0)
#                 if exp_val is not None and rs.option.exposure in opts:
#                     s.set_option(rs.option.exposure, float(exp_val))
#                 if gain_val is not None and rs.option.gain in opts:
#                     s.set_option(rs.option.gain, float(gain_val))

#             # white balance
#             if rs.option.enable_auto_white_balance in opts:
#                 wb_val = None
#                 if rs.option.white_balance in opts:
#                     wb_val = s.get_option(rs.option.white_balance)
#                 s.set_option(rs.option.enable_auto_white_balance, 0)
#                 if wb_val is not None and rs.option.white_balance in opts:
#                     s.set_option(rs.option.white_balance, float(wb_val))

#         print("[INFO] Froze AE/AWB (best-effort).")
#     except Exception as e:
#         print(f"[WARN] Freeze AE/AWB failed (non-fatal): {e}")


# # ===================== Mouse callback =====================
# def on_mouse(event, x, y, flags, param):
#     global clicked_pts, H, bg_gray, bg_med, preview_box_warped, empty_counter
#     global stable_count, last_rect_params

#     if event == cv2.EVENT_LBUTTONDOWN:
#         if len(clicked_pts) < 4:
#             clicked_pts.append((x, y))
#             print(f"[INFO] Clicked {len(clicked_pts)}/4: ({x}, {y})")
#             if len(clicked_pts) == 4:
#                 H = compute_homography_from_clicks(clicked_pts)
#                 bg_gray = None
#                 bg_med = None
#                 empty_counter = 0
#                 preview_box_warped = None
#                 stable_count = 0
#                 last_rect_params = None
#                 print("[INFO] Board set. Press 'b' with EMPTY board to capture background.")
#         else:
#             print("[INFO] Already have 4 points. Press 'c' to clear and reselect.")


# # ===================== Save =====================
# def save_xyz_csv(path, pts_warp_xy):
#     os.makedirs(DATA_DIR, exist_ok=True)
#     pts_warp_xy = np.asarray(pts_warp_xy, dtype=np.float32).reshape(-1, 2)
#     xyz = warpxy_to_worldXYZ(pts_warp_xy)
#     np.savetxt(path, xyz, delimiter=",", header="x,y,z", comments="", fmt="%.9f")
#     print(f"[INFO] Saved {xyz.shape[0]} world keypoints XYZ to: {path}")
#     for i, p in enumerate(xyz, start=1):
#         print(f"  {i:02d}: ({p[0]:.6f}, {p[1]:.6f}, {p[2]:.6f})")


# # ===================== MAIN =====================
# def main():
#     global H, bg_gray, bg_med, preview_box_warped, clicked_pts, empty_counter
#     global stable_count, last_rect_params

#     pipeline = rs.pipeline()
#     config = rs.config()
#     config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
#     profile = pipeline.start(config)

#     # intrinsics for undistortion
#     color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
#     intr = color_profile.get_intrinsics()

#     K = np.array([[intr.fx, 0, intr.ppx],
#                   [0, intr.fy, intr.ppy],
#                   [0,       0,      1]], dtype=np.float32)
#     dist = np.array(intr.coeffs, dtype=np.float32)

#     w, h = intr.width, intr.height
#     newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), UNDISTORT_ALPHA)
#     map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, newK, (w, h), cv2.CV_16SC2)

#     cv2.namedWindow("color_undistorted", cv2.WINDOW_NORMAL)
#     cv2.resizeWindow("color_undistorted", 1100, 800)
#     cv2.setMouseCallback("color_undistorted", on_mouse)

#     cv2.namedWindow("warped", cv2.WINDOW_NORMAL)
#     cv2.namedWindow("ink_mask", cv2.WINDOW_NORMAL)

#     total_points = 4 + N_LINE_POINTS
#     print("[INFO] Robust demo mode: AE/AWB freeze + median alignment + auto background refresh.")
#     print("[INFO] Workflow:")
#     print("  1) Click board corners TL -> TR -> BR -> BL on UNDISTORTED feed")
#     print("  2) Press 'b' with EMPTY board to capture background (also freezes AE/AWB)")
#     print("  3) Draw, verify numbers 1..{} on screen".format(total_points))
#     print("  4) Press 'f' to save SOURCE XYZ")
#     print("  5) Press 'g' to save TARGET XYZ")
#     print("Keys: b=background, f=save source, g=save target, c=clear, q=quit")

#     try:
#         while True:
#             frames = pipeline.wait_for_frames()
#             cf = frames.get_color_frame()
#             if not cf:
#                 continue

#             frame = np.asanyarray(cf.get_data())
#             undist = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)
#             draw_click_ui(undist)

#             warped = None
#             mask = None

#             combined_pts_warp = None

#             if H is not None:
#                 warped = warp_board(undist, H)

#                 mask, gray0, gray_blur = compute_ink_mask(warped)

#                 # If mask explodes (lighting/shadow), don't update rect this frame
#                 if bg_gray is not None and area_ratio(mask) > MAX_INK_AREA_RATIO:
#                     # keep previous preview, just show mask
#                     pass
#                 else:
#                     box = tight_rotated_box_from_mask(mask)
#                     if box is not None:
#                         box_1234 = semantic_order_1_to_4_clockwise(box)
#                         rp = rect_params_from_box(box_1234)

#                         if last_rect_params is None or rect_similar(last_rect_params, rp):
#                             stable_count += 1
#                         else:
#                             stable_count = 0
#                         last_rect_params = rp

#                         if stable_count >= STABLE_FRAMES_REQUIRED:
#                             if preview_box_warped is None:
#                                 preview_box_warped = box_1234
#                             else:
#                                 preview_box_warped = (SMOOTH_ALPHA * box_1234 +
#                                                       (1.0 - SMOOTH_ALPHA) * preview_box_warped).astype(np.float32)
#                     else:
#                         stable_count = 0
#                         last_rect_params = None

#                 # Prepare points + draw
#                 if preview_box_warped is not None:
#                     line_pts = sample_major_axis_centerline_pts(preview_box_warped, n=N_LINE_POINTS)
#                     if line_pts is not None:
#                         combined_pts_warp = np.vstack([preview_box_warped, line_pts]).astype(np.float32)
#                     else:
#                         combined_pts_warp = preview_box_warped.copy()

#                     # draw on warped
#                     draw_poly(warped, preview_box_warped, color=(0, 255, 0))
#                     draw_numbered_points(warped, preview_box_warped, start_index=1, color=(0, 255, 0))
#                     if line_pts is not None:
#                         draw_numbered_points(warped, line_pts, start_index=5, color=(0, 255, 0))
#                         cv2.line(warped,
#                                  (int(line_pts[0, 0]), int(line_pts[0, 1])),
#                                  (int(line_pts[-1, 0]), int(line_pts[-1, 1])),
#                                  (0, 255, 0), 1)

#                     # draw on undistorted
#                     back_box = map_points_back(preview_box_warped, H)
#                     draw_poly(undist, back_box, color=(0, 255, 0))
#                     draw_numbered_points(undist, back_box, start_index=1, color=(0, 255, 0))
#                     if line_pts is not None:
#                         back_line = map_points_back(line_pts, H)
#                         draw_numbered_points(undist, back_line, start_index=5, color=(0, 255, 0))
#                         cv2.line(undist,
#                                  (int(back_line[0, 0]), int(back_line[0, 1])),
#                                  (int(back_line[-1, 0]), int(back_line[-1, 1])),
#                                  (0, 255, 0), 1)

#                 cv2.imshow("warped", warped)
#                 cv2.imshow("ink_mask", mask)

#             cv2.imshow("color_undistorted", undist)

#             key = cv2.waitKey(1) & 0xFF

#             if key == ord('q') or key == 27:
#                 print("[INFO] Quit.")
#                 break

#             elif key == ord('c'):
#                 clicked_pts = []
#                 H = None
#                 bg_gray = None
#                 bg_med = None
#                 empty_counter = 0
#                 preview_box_warped = None
#                 stable_count = 0
#                 last_rect_params = None
#                 print("[INFO] Cleared. Click 4 board corners again (TL->TR->BR->BL).")

#             elif key == ord('b'):
#                 if H is None:
#                     print("[WARN] Need 4 corner clicks first.")
#                 else:
#                     warped_now = warp_board(undist, H)
#                     g0 = cv2.cvtColor(warped_now, cv2.COLOR_BGR2GRAY)
#                     g_blur = cv2.GaussianBlur(g0, (5, 5), 0)

#                     bg_gray = g_blur.copy()
#                     bg_med = float(np.median(bg_gray))
#                     empty_counter = 0

#                     # also freeze camera so robot motion doesn't re-expose you into chaos
#                     freeze_realsense_ae_awb(pipeline)

#                     preview_box_warped = None
#                     stable_count = 0
#                     last_rect_params = None

#                     print("[INFO] Captured empty-board background. (Median aligned subtraction active)")

#             elif key == ord('f'):
#                 if combined_pts_warp is None or combined_pts_warp.shape[0] != (4 + N_LINE_POINTS):
#                     print("[WARN] Keypoints not ready yet; cannot save SOURCE.")
#                 else:
#                     save_xyz_csv(SOURCE_CSV, combined_pts_warp)

#             elif key == ord('g'):
#                 if combined_pts_warp is None or combined_pts_warp.shape[0] != (4 + N_LINE_POINTS):
#                     print("[WARN] Keypoints not ready yet; cannot save TARGET.")
#                 else:
#                     save_xyz_csv(TARGET_CSV, combined_pts_warp)

#     finally:
#         pipeline.stop()
#         cv2.destroyAllWindows()


# if __name__ == "__main__":
#     main()





