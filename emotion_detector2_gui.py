import cv2

# IMPORTANT: import your original model2 exactly as-is
import emotion_detector2 as m2


def predict_emotions(frame_bgr, return_debug=False):
    """
    Wrapper for GUI:
    Converts your original model2 outputs into the standard GUI format:
    [{"bbox":(x1,y1,x2,y2), "label":..., "confidence":...}]
    """
    face_box = m2.detect_face(frame_bgr)
    if face_box is None:
        return []

    # your original detect_face returns (x, y, w, h)
    x, y, w, h = face_box

    H, W = frame_bgr.shape[:2]
    x = max(0, min(x, W - 2))
    y = max(0, min(y, H - 2))
    w = max(1, min(w, W - x))
    h = max(1, min(h, H - y))

    face = frame_bgr[y:y+h, x:x+w]
    if face.size == 0:
        return []

    # use your original pipeline (unchanged)
    face_gray = m2.preprocess_face(face)
    forehead, eye_region, nose_region, mouth_region = m2.split_face(face_gray)
    features = m2.extract_features(forehead, eye_region, nose_region, mouth_region)
    emotion, scores = m2.classify_emotion(features)

    # confidence derived from your rule-score strength (NOT ML)
    max_score = max(scores.values()) if scores else 0
    confidence = min(1.0, max_score / 10.0)

    rec = {
        "bbox": (x, y, x + w, y + h),
        "label": emotion,
        "confidence": float(confidence),
        "scores": scores,
        "features": features,
    }

    if return_debug:
        rec["debug"] = {"face_box_xywh": (x, y, w, h)}

    return [rec]


def draw_predictions(image_bgr, preds, show_conf=True, show_raw=False, draw_ellipse=False):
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
        cv2.putText(out, label, (x1, y_text),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    return out
