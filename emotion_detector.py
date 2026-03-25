"""
PURE Digital Image Processing Emotion Detection (NO ML) — Final (Stable Emotions + Strong Face Box)
==================================================================================================
✅ No ML, no pretrained models, no Haar cascades, no MediaPipe, no DNNs.

Improvements (DIP-only):
1) Same strong face rectangle (skin mask + convex hull + face-like bbox + bbox smoothing + CamShift tracking)
2) Emotion stability upgrades:
   - QUALITY GATING: if eyes+mouth are unreliable, keep last stable label (prevents random flips)
   - Stronger normalization of mouth features
   - Extra smoothing for mouth corner drop (helps SAD)
   - Confidence-based hysteresis (only switch label when confidence is high enough)

Run:
    python emotion_dip_stable.py

Install:
    pip install opencv-python numpy
"""

import cv2
import numpy as np
from collections import deque, Counter


# ============================================================
# Utility helpers
# ============================================================
def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def safe_div(a, b, eps=1e-6):
    return float(a) / float(b + eps)

def largest_contour(contours):
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)

def bbox_from_contour(cnt):
    x, y, w, h = cv2.boundingRect(cnt)
    return x, y, x + w, y + h

def pad_bbox(b, W, H, pad=0.12):
    x1, y1, x2, y2 = b
    bw = x2 - x1
    bh = y2 - y1
    x1 = clamp(int(x1 - pad * bw), 0, W - 2)
    y1 = clamp(int(y1 - pad * bh), 0, H - 2)
    x2 = clamp(int(x2 + pad * bw), x1 + 1, W - 1)
    y2 = clamp(int(y2 + pad * bh), y1 + 1, H - 1)
    return x1, y1, x2, y2

def bbox_area(b):
    x1, y1, x2, y2 = b
    return max(0, x2 - x1) * max(0, y2 - y1)

def face_like_bbox(bbox, W, H):
    """
    Shape the detected skin bbox into a more face-like bbox:
    - cut bottom (neck)
    - shrink sides a bit (ears/background)
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    if w <= 1 or h <= 1:
        return bbox

    # remove neck: cut lower part
    y2 = y1 + int(0.85 * h)

    # shrink sides
    x1 = x1 + int(0.08 * w)
    x2 = x2 - int(0.08 * w)

    # small top trim
    y1 = y1 + int(0.03 * h)

    x1 = clamp(int(x1), 0, W - 2)
    y1 = clamp(int(y1), 0, H - 2)
    x2 = clamp(int(x2), x1 + 1, W - 1)
    y2 = clamp(int(y2), y1 + 1, H - 1)
    return (x1, y1, x2, y2)


# ============================================================
# Feature smoothing (temporal)
# ============================================================
class FeatureSmoother:
    def __init__(self, win=7):
        self.buf = deque(maxlen=win)

    def update(self, feats):
        self.buf.append(feats)
        keys = feats.keys()
        avg = {}
        for k in keys:
            avg[k] = float(np.mean([f[k] for f in self.buf]))
        return avg


# ============================================================
# 100% DIP Detector Class
# ============================================================
class EmotionDIPDetector:
    def __init__(
        self,
        feature_smooth_win=7,
        vote_win=9,
        hysteresis_min_hold=6,
        redetect_every=25,
        bbox_smooth_win=7
    ):
        # Adaptive skin thresholds (start typical)
        self.skin_lower = np.array([0, 133, 77], dtype=np.uint8)
        self.skin_upper = np.array([255, 173, 127], dtype=np.uint8)

        # Tracking state (CamShift)
        self.track_window = None
        self.track_hist = None
        self.frames_since_detect = 10_000
        self.redetect_every = redetect_every

        # Stabilization
        self.feat_smoother = FeatureSmoother(win=feature_smooth_win)
        self.label_history = deque(maxlen=vote_win)
        self.conf_history = deque(maxlen=vote_win)
        self.current_label = "neutral"
        self.hold_count = 0
        self.hysteresis_min_hold = hysteresis_min_hold

        # BBox smoothing
        self.bbox_history = deque(maxlen=bbox_smooth_win)

        # ✅ Extra smoothing for mouth corner drop (helps SAD)
        self.corner_hist = deque(maxlen=7)

    # --------------------------
    # Smooth bbox to reduce jitter
    # --------------------------
    def _smooth_bbox(self, bbox):
        self.bbox_history.append(bbox)
        xs1 = [b[0] for b in self.bbox_history]
        ys1 = [b[1] for b in self.bbox_history]
        xs2 = [b[2] for b in self.bbox_history]
        ys2 = [b[3] for b in self.bbox_history]
        return (
            int(np.mean(xs1)),
            int(np.mean(ys1)),
            int(np.mean(xs2)),
            int(np.mean(ys2)),
        )

    # --------------------------
    # Adaptive skin threshold update from cheek patch
    # --------------------------
    def _update_skin_thresholds_from_face(self, frame_bgr, face_bbox):
        H, W = frame_bgr.shape[:2]
        x1, y1, x2, y2 = face_bbox
        fw = max(1, x2 - x1)
        fh = max(1, y2 - y1)

        # cheek patch: mid-left region
        px1 = x1 + int(0.25 * fw)
        px2 = x1 + int(0.45 * fw)
        py1 = y1 + int(0.35 * fh)
        py2 = y1 + int(0.55 * fh)

        px1 = clamp(px1, 0, W - 2)
        px2 = clamp(px2, px1 + 1, W - 1)
        py1 = clamp(py1, 0, H - 2)
        py2 = clamp(py2, py1 + 1, H - 1)

        patch = frame_bgr[py1:py2, px1:px2]
        if patch.size < 200:
            return

        ycrcb = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
        Cr = ycrcb[:, :, 1].astype(np.float32)
        Cb = ycrcb[:, :, 2].astype(np.float32)

        cr_mean, cr_std = float(Cr.mean()), float(Cr.std())
        cb_mean, cb_std = float(Cb.mean()), float(Cb.std())

        k = 2.0
        cr_lo = int(clamp(cr_mean - k * cr_std, 120, 180))
        cr_hi = int(clamp(cr_mean + k * cr_std, 135, 200))
        cb_lo = int(clamp(cb_mean - k * cb_std, 60, 120))
        cb_hi = int(clamp(cb_mean + k * cb_std, 85, 150))

        self.skin_lower = np.array([0, cr_lo, cb_lo], dtype=np.uint8)
        self.skin_upper = np.array([255, cr_hi, cb_hi], dtype=np.uint8)

    # --------------------------
    # Skin mask (DIP)
    # --------------------------
    def _skin_mask(self, frame_bgr):
        blur = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
        ycrcb = cv2.cvtColor(blur, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, self.skin_lower, self.skin_upper)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        return mask

    # --------------------------
    # Detect face bbox from skin mask (DIP)
    # uses convex hull bbox + face_like shaping
    # --------------------------
    def _detect_face_bbox_skin(self, frame_bgr, search_roi=None):
        H, W = frame_bgr.shape[:2]

        if search_roi is None:
            roi_bgr = frame_bgr
            ox, oy = 0, 0
        else:
            sx1, sy1, sx2, sy2 = search_roi
            roi_bgr = frame_bgr[sy1:sy2, sx1:sx2]
            ox, oy = sx1, sy1
            if roi_bgr.size == 0:
                return None, None

        mask = self._skin_mask(roi_bgr)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = largest_contour(contours)
        if cnt is None:
            return None, mask

        if cv2.contourArea(cnt) < 0.02 * (roi_bgr.shape[0] * roi_bgr.shape[1]):
            return None, mask

        hull = cv2.convexHull(cnt)
        x1, y1, x2, y2 = bbox_from_contour(hull)

        bbox = (x1 + ox, y1 + oy, x2 + ox, y2 + oy)
        bbox = pad_bbox(bbox, W, H, pad=0.10)
        bbox = face_like_bbox(bbox, W, H)
        return bbox, mask

    # --------------------------
    # Init CamShift tracker (DIP)
    # --------------------------
    def _init_tracker(self, frame_bgr, face_bbox):
        x1, y1, x2, y2 = face_bbox
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        self.track_window = (x1, y1, w, h)

        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        Cr = ycrcb[:, :, 1]

        mask = self._skin_mask(frame_bgr)
        roi_cr = Cr[y1:y2, x1:x2]
        roi_mask = mask[y1:y2, x1:x2]

        hist = cv2.calcHist([roi_cr], [0], roi_mask, [32], [0, 256])
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
        self.track_hist = hist

    # --------------------------
    # Update tracker bbox (DIP)
    # --------------------------
    def _update_tracker(self, frame_bgr):
        if self.track_window is None or self.track_hist is None:
            return None

        H, W = frame_bgr.shape[:2]
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        Cr = ycrcb[:, :, 1]

        backproj = cv2.calcBackProject([Cr], [0], self.track_hist, [0, 256], scale=1)
        skin = self._skin_mask(frame_bgr)
        backproj = cv2.bitwise_and(backproj, backproj, mask=skin)

        term = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)
        ret, self.track_window = cv2.CamShift(backproj, self.track_window, term)

        pts = cv2.boxPoints(ret)
        pts = np.int32(pts)
        x, y, w, h = cv2.boundingRect(pts)

        x1 = clamp(x, 0, W - 2)
        y1 = clamp(y, 0, H - 2)
        x2 = clamp(x + w, x1 + 1, W - 1)
        y2 = clamp(y + h, y1 + 1, H - 1)

        if (x2 - x1) * (y2 - y1) < 0.005 * (W * H):
            return None

        bbox = face_like_bbox((x1, y1, x2, y2), W, H)
        return bbox

    # --------------------------
    # Eyes (DIP)
    # --------------------------
    def _detect_eyes(self, face_gray):
        h, w = face_gray.shape[:2]
        roi = face_gray[0:int(0.55 * h), :]

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        eq = clahe.apply(roi)

        thr = cv2.adaptiveThreshold(eq, 255,
                                    cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY_INV, 25, 10)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < (w * h) * 0.0008 or area > (w * h) * 0.02:
                continue
            x, y, cw, ch = cv2.boundingRect(c)
            aspect = safe_div(cw, ch)
            if 0.6 < aspect < 4.0:
                cx = x + cw / 2.0
                cy = y + ch / 2.0
                candidates.append((area, (x, y, x + cw, y + ch), (cx, cy)))

        if len(candidates) < 2:
            return None, thr

        candidates.sort(key=lambda t: t[0], reverse=True)
        best = candidates[:8]
        best.sort(key=lambda t: t[2][0])
        left = best[0]
        right = best[-1]

        if (right[2][0] - left[2][0]) < 0.15 * w:
            return None, thr
        if abs(left[2][1] - right[2][1]) > 0.15 * h:
            return None, thr

        return (left[1], right[1]), thr

    # --------------------------
    # Mouth (DIP)
    # --------------------------
    def _detect_mouth(self, face_bgr):
        h, w = face_bgr.shape[:2]
        y_start = int(0.55 * h)
        roi = face_bgr[y_start:h, :]

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        lower1 = np.array([0, 60, 50], dtype=np.uint8)
        upper1 = np.array([12, 255, 255], dtype=np.uint8)
        lower2 = np.array([160, 60, 50], dtype=np.uint8)
        upper2 = np.array([179, 255, 255], dtype=np.uint8)

        mask = cv2.bitwise_or(cv2.inRange(hsv, lower1, upper1),
                              cv2.inRange(hsv, lower2, upper2))

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = largest_contour(contours)
        if cnt is None or cv2.contourArea(cnt) < (w * h) * 0.002:
            return None, mask

        x, y, mw, mh = cv2.boundingRect(cnt)
        if mw < 0.25 * w:
            return None, mask

        mouth_box = (x, y + y_start, x + mw, y + mh + y_start)
        return mouth_box, mask

    # --------------------------
    # Mouth corners (DIP)
    # --------------------------
    def _mouth_corners_from_edges(self, face_gray, mouth_box):
        if mouth_box is None:
            return 0.0, None

        h, w = face_gray.shape[:2]
        mx1, my1, mx2, my2 = mouth_box
        mx1 = clamp(mx1, 0, w - 2)
        mx2 = clamp(mx2, mx1 + 1, w - 1)
        my1 = clamp(my1, 0, h - 2)
        my2 = clamp(my2, my1 + 1, h - 1)

        roi = face_gray[my1:my2, mx1:mx2]
        if roi.size == 0:
            return 0.0, None

        blur = cv2.GaussianBlur(roi, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges = cv2.dilate(edges, ker, iterations=1)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = largest_contour(contours)
        if cnt is None or cv2.contourArea(cnt) < 20:
            return 0.0, None

        pts = cnt.reshape(-1, 2)
        li = np.argmin(pts[:, 0])
        ri = np.argmax(pts[:, 0])
        lx, ly = pts[li]
        rx, ry = pts[ri]

        lx_f, ly_f = int(lx + mx1), int(ly + my1)
        rx_f, ry_f = int(rx + mx1), int(ry + my1)

        cy = (my1 + my2) / 2.0
        corners_avg_y = (ly_f + ry_f) / 2.0
        mh = max(1.0, my2 - my1)
        corner_drop = float((corners_avg_y - cy) / mh)  # + down => sad

        return corner_drop, ((lx_f, ly_f), (rx_f, ry_f))

    # --------------------------
    # Extract features (DIP)
    # --------------------------
    def _extract_features(self, face_bgr, face_gray, eyes_boxes, mouth_box):
        h, w = face_gray.shape[:2]
        f = {
            "eye_open": 0.0,
            "eye_asym": 0.0,
            "mouth_open": 0.0,
            "mouth_width": 0.0,
            "smile": 0.0,
            "mouth_edge_density": 0.0,
            "mouth_diag": 0.0,
            "corner_drop": 0.0,
        }

        if eyes_boxes is not None:
            (lx1, ly1, lx2, ly2), (rx1, ry1, rx2, ry2) = eyes_boxes
            lw, lh = (lx2 - lx1), (ly2 - ly1)
            rw, rh = (rx2 - rx1), (rx2 - rx1)
            # NOTE: keep original geometry style (typo fix is safe):
            rw = (rx2 - rx1)
            rh = (ry2 - ry1)

            l_open = safe_div(lh, lw)
            r_open = safe_div(rh, rw)
            f["eye_open"] = (l_open + r_open) / 2.0
            f["eye_asym"] = abs(l_open - r_open)

        corners = None
        if mouth_box is not None:
            mx1, my1, mx2, my2 = mouth_box
            mx1 = clamp(mx1, 0, w - 2)
            mx2 = clamp(mx2, mx1 + 1, w - 1)
            my1 = clamp(my1, 0, h - 2)
            my2 = clamp(my2, my1 + 1, h - 1)

            mouth_roi = face_gray[my1:my2, mx1:mx2]
            mh = max(1, my2 - my1)
            mw = max(1, mx2 - mx1)

            # normalized mouth sizes
            mw_n = safe_div(mw, w)
            mh_n = safe_div(mh, h)

            f["mouth_width"] = mw_n

            blur = cv2.GaussianBlur(mouth_roi, (5, 5), 0)
            edges = cv2.Canny(blur, 50, 150)
            edge_density = float(np.mean(edges > 0))
            f["mouth_edge_density"] = edge_density

            # ✅ More stable mouth openness + smile definitions
            f["mouth_open"] = 0.75 * mh_n + 0.25 * edge_density
            f["smile"] = float(mw_n - 1.15 * mh_n)

            gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
            mag = cv2.magnitude(gx, gy) + 1e-6
            ang = cv2.phase(gx, gy, angleInDegrees=True)

            strong = mag > np.percentile(mag, 80)
            ang_s = ang[strong]
            if ang_s.size > 0:
                diag45 = np.mean((ang_s > 20) & (ang_s < 70))
                diag135 = np.mean((ang_s > 110) & (ang_s < 160))
                f["mouth_diag"] = float(diag45 + diag135)

            corner_drop, corners = self._mouth_corners_from_edges(face_gray, mouth_box)

            # ✅ Smooth corner_drop separately (helps SAD)
            self.corner_hist.append(corner_drop)
            corner_drop = float(np.mean(self.corner_hist))
            f["corner_drop"] = corner_drop

        return f, corners

    # --------------------------
    # Classify (DIP rules)
    # --------------------------
    def _classify(self, f):
        eye_open = np.clip((f["eye_open"] - 0.15) / 0.35, 0, 1)
        eye_asym = np.clip((f["eye_asym"] - 0.03) / 0.20, 0, 1)
        mouth_open = np.clip((f["mouth_open"] - 0.05) / 0.25, 0, 1)
        mouth_w = np.clip((f["mouth_width"] - 0.25) / 0.35, 0, 1)
        smile = np.clip((f["smile"] + 0.10) / 0.35, 0, 1)
        edge = np.clip((f["mouth_edge_density"] - 0.04) / 0.20, 0, 1)
        mouth_diag = np.clip((f["mouth_diag"] - 0.03) / 0.20, 0, 1)

        sad_corner = np.clip((f["corner_drop"] + 0.05) / 0.25, 0, 1)
        happy_corner = np.clip((-f["corner_drop"] + 0.05) / 0.25, 0, 1)

        # Neutral gate (stops random emotions on neutral face)
        neutral_gate = (mouth_open < 0.25 and edge < 0.25 and mouth_diag < 0.25 and eye_asym < 0.25)
        if neutral_gate:
            return "neutral", 0.90, {"neutral": 1.0}

        scores = {
            "surprised": 0.55 * eye_open + 0.80 * mouth_open + 0.15 * mouth_w,
            "happy":     0.55 * smile + 0.25 * mouth_w + 0.25 * mouth_diag + 0.45 * happy_corner + 0.05 * (1 - mouth_open),
            # ✅ SAD boosted using corner drop
            "sad":       0.40 * (1 - smile) + 0.15 * (1 - mouth_open) + 0.25 * mouth_diag + 0.85 * sad_corner,
            "angry":     0.55 * (1 - smile) + 0.45 * eye_asym + 0.10 * edge,
            "confused":  0.75 * eye_asym + 0.20 * (1 - mouth_open) + 0.10 * eye_open,
            "neutral":   0.55 * (1 - mouth_open) + 0.35 * (1 - eye_asym) + 0.25 * (1 - mouth_diag),
        }

        items = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_label, best_score = items[0]
        second_score = items[1][1] if len(items) > 1 else 0.0
        margin = best_score - second_score
        confidence = float(np.clip(margin / 0.30, 0.0, 1.0))

        if best_score < 0.45 or confidence < 0.25:
            best_label = "neutral"

        return best_label, confidence, scores

    # --------------------------
    # Majority vote + confidence hysteresis (improved)
    # --------------------------
    def _stabilize_label(self, label, conf):
        self.label_history.append(label)
        self.conf_history.append(conf)

        maj = Counter(self.label_history).most_common(1)[0][0]
        avg_conf = float(np.mean(self.conf_history)) if self.conf_history else conf

        # ✅ If confidence is low, keep current label
        if avg_conf < 0.45:
            return self.current_label, avg_conf * 0.9

        # If same, accept
        if maj == self.current_label:
            self.hold_count = 0
            return self.current_label, avg_conf

        # Need more frames to switch
        self.hold_count += 1
        if self.hold_count < (self.hysteresis_min_hold + 2):
            return self.current_label, avg_conf * 0.95

        self.current_label = maj
        self.hold_count = 0
        return self.current_label, avg_conf

    # --------------------------
    # Main prediction
    # --------------------------
    def predict(self, frame_bgr, return_debug=False):
        H, W = frame_bgr.shape[:2]
        debug = {}

        tracked_bbox = self._update_tracker(frame_bgr)

        need_redetect = (
            tracked_bbox is None
            or self.frames_since_detect >= self.redetect_every
            or bbox_area(tracked_bbox) < 0.01 * (W * H)
        )

        face_bbox = None
        skin_mask_full = None

        if need_redetect:
            search_roi = None
            if tracked_bbox is not None:
                search_roi = pad_bbox(tracked_bbox, W, H, pad=0.35)

            face_bbox, _ = self._detect_face_bbox_skin(frame_bgr, search_roi=search_roi)

            if face_bbox is not None:
                self.frames_since_detect = 0
                self._update_skin_thresholds_from_face(frame_bgr, face_bbox)
                self._init_tracker(frame_bgr, face_bbox)
            else:
                self.frames_since_detect += 1
                if tracked_bbox is not None:
                    face_bbox = tracked_bbox
                else:
                    return []
        else:
            face_bbox = tracked_bbox
            self.frames_since_detect += 1

        # Smooth face bbox to stabilize rectangle
        face_bbox = self._smooth_bbox(face_bbox)
        face_bbox = face_like_bbox(face_bbox, W, H)

        x1, y1, x2, y2 = face_bbox
        face_bgr = frame_bgr[y1:y2, x1:x2].copy()
        if face_bgr.size == 0:
            return []
        face_gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)

        eyes_boxes, eye_thr = self._detect_eyes(face_gray)
        mouth_box, mouth_mask = self._detect_mouth(face_bgr)

        # ✅ QUALITY GATING: if both are missing, keep last stable label
        if eyes_boxes is None and mouth_box is None:
            rec = {
                "bbox": (x1, y1, x2, y2),
                "label": self.current_label,
                "confidence": 0.30,
                "label_raw": "neutral",
                "confidence_raw": 0.20,
                "features": {},
                "scores": {},
            }
            return [rec]

        feats, mouth_corners = self._extract_features(face_bgr, face_gray, eyes_boxes, mouth_box)
        feats = self.feat_smoother.update(feats)

        label_raw, conf_raw, scores = self._classify(feats)
        label, conf = self._stabilize_label(label_raw, conf_raw)

        rec = {
            "bbox": (x1, y1, x2, y2),
            "label": label,
            "confidence": float(conf),
            "label_raw": label_raw,
            "confidence_raw": float(conf_raw),
            "features": feats,
            "scores": scores,
        }

        if return_debug:
            skin_mask_full = self._skin_mask(frame_bgr)
            debug["skin_mask_full"] = skin_mask_full
            debug["eye_threshold_face"] = eye_thr
            debug["mouth_mask_face"] = mouth_mask
            debug["skin_lower"] = self.skin_lower.copy()
            debug["skin_upper"] = self.skin_upper.copy()
            debug["mouth_corners_facecoords"] = mouth_corners
            rec["debug"] = debug

        return [rec]


# ============================================================
# Convenience global detector + wrapper
# ============================================================
_GLOBAL = EmotionDIPDetector()

def predict_emotions(frame_bgr, return_debug=False):
    return _GLOBAL.predict(frame_bgr, return_debug=return_debug)


# ============================================================
# Drawing helper
# ============================================================
def draw_predictions(image_bgr, preds, show_conf=True, show_raw=False, draw_ellipse=False):
    out = image_bgr.copy()
    for p in preds:
        x1, y1, x2, y2 = p["bbox"]

        if draw_ellipse:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            ax = max(1, (x2 - x1) // 2)
            ay = max(1, (y2 - y1) // 2)
            cv2.ellipse(out, (cx, cy), (ax, ay), 0, 0, 360, (0, 255, 0), 2)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)

        text = p["label"]
        if show_conf:
            text = f"{text} ({p['confidence']:.2f})"
        if show_raw:
            text += f" | raw: {p['label_raw']} ({p['confidence_raw']:.2f})"

        y_text = y1 - 10 if y1 > 20 else y2 + 25
        cv2.putText(out, text, (x1, y_text),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    return out


# ============================================================
# Demo: Webcam
# ============================================================
if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Camera not accessible. Try VideoCapture(1) or check permissions.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        preds = predict_emotions(frame, return_debug=False)
        vis = draw_predictions(frame, preds, show_conf=True, show_raw=False, draw_ellipse=False)

        cv2.imshow("Pure DIP Emotion Detection (NO ML) — Stable", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()
