"""
emotion_detector2_gui.py  (WRAPPER MODULE — Option A)
=====================================================
✅ This file DOES NOT change your original Model 2 code.
✅ It only "wraps" it so your GUI can call:

    - predict_emotions(frame_bgr, return_debug=False)
    - draw_predictions(image_bgr, preds, ...)

IMPORTANT:
1) Keep your original model2 code EXACTLY as-is in a file named:
      emotion_detector2_original.py
   (same folder as this wrapper + your GUI)

2) If your original file currently has a name like:
      emotion-detector2.py
   rename it to:
      emotion_detector2_original.py
   because Python cannot import modules that contain "-".

Install:
    pip install opencv-python numpy
"""

import cv2

# Import your original model2 file (unchanged)
import emotion_detector2 as m2


def predict_emotions(frame_bgr, return_debug=False):
    """
    GUI-friendly predictor using your original functions unchanged.

    Returns:
        [] if no face
        otherwise:
        [{
            "bbox": (x1, y1, x2, y2),
            "label": "Happy"/"Sad"/"Angry"/"Surprised"/"Neutral",
            "confidence": float 0..1 (derived from your rule score, not ML),
            "scores": dict,
            "features": dict,
            "debug": optional dict
        }]
    """
    face_box = m2.detect_face(frame_bgr)
    if face_box is None:
        return []

    # Your original detect_face returns (x, y, w, h)
    x, y, w, h = face_box

    # Safety clamps
    H, W = frame_bgr.shape[:2]
    x = max(0, min(x, W - 2))
    y = max(0, min(y, H - 2))
    w = max(1, min(w, W - x))
    h = max(1, min(h, H - y))

    face = frame_bgr[y:y + h, x:x + w]
    if face.size == 0:
        return []

    # Use your original pipeline as-is
    face_gray = m2.preprocess_face(face)
    forehead, eye_region, nose_region, mouth_region = m2.split_face(face_gray)
    features = m2.extract_features(forehead, eye_region, nose_region, mouth_region)
    emotion, scores = m2.classify_emotion(features)

    # Confidence: derived from your score strength (NOT ML)
    # If all scores are low -> low confidence
    max_score = max(scores.values()) if scores else 0
    # scale roughly; you can adjust 10.0 if you want
    confidence = float(min(1.0, max_score / 10.0))

    rec = {
        "bbox": (x, y, x + w, y + h),
        "label": emotion,
        "confidence": confidence,
        "scores": scores,
        "features": features,
    }

    if return_debug:
        rec["debug"] = {
            "face_box_xywh": (x, y, w, h)
        }

    return [rec]


def draw_predictions(image_bgr, preds, show_conf=True, show_raw=False, draw_ellipse=False):
    """
    Simple drawing function for GUI compatibility.
    """
    out = image_bgr.copy()

    if not preds:
        return out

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

        label = p.get("label", "")
        if show_conf:
            label = f"{label} ({p.get('confidence', 0.0):.2f})"

        y_text = y1 - 10 if y1 > 20 else y2 + 25
        cv2.putText(
            out,
            label,
            (x1, y_text),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

    return out


# Optional quick test (does not affect GUI)
if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Camera not accessible.")

    print("Wrapper test running. Press ESC to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        preds = predict_emotions(frame)
        vis = draw_predictions(frame, preds)

        if not preds:
            cv2.putText(vis, "No face detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("emotion_detector2_gui wrapper test", vis)
        if (cv2.waitKey(1) & 0xFF) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
