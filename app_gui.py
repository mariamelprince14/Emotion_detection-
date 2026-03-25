import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np

# -----------------------------
# Import your two models
# -----------------------------
# Model 1 (my DIP code)
try:
    import emotion_detector as model1
except Exception as e:
    model1 = None
    print("Could not import emotion_dip_stable.py:", e)

# Model 2 (your second file)
try:
    import emotion_detector2_gui as model2
except Exception as e:
    model2 = None
    print("Could not import emotion_detector2.py:", e)


# -----------------------------
# Helpers
# -----------------------------
def run_camera(model_module, window_title="Emotion Detector"):
    if model_module is None:
        messagebox.showerror(
            "Model not found",
            "This model file could not be imported.\n"
            "Make sure it is a .py file in the same folder and the name matches."
        )
        return

    ok = messagebox.askyesno(
        "Camera Permission",
        "Can I open your camera for emotion detection? 📷🙂"
    )
    if not ok:
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Camera Error", "Could not open the camera.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        preds = model_module.predict_emotions(frame, return_debug=False)

        # If your model file has draw_predictions, use it.
        if hasattr(model_module, "draw_predictions"):
            vis = model_module.draw_predictions(frame, preds, show_conf=True, show_raw=False, draw_ellipse=False)
        else:
            # simple fallback drawing
            vis = frame.copy()
            if preds:
                p = preds[0]
                x1, y1, x2, y2 = p["bbox"]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(vis, p["label"], (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow(window_title + " (Press ESC to close)", vis)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()


def run_image_upload(model_module):
    if model_module is None:
        messagebox.showerror(
            "Model not found",
            "This model file could not be imported.\n"
            "Make sure it is a .py file in the same folder and the name matches."
        )
        return

    file_path = filedialog.askopenfilename(
        title="Choose an image",
        filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp")]
    )
    if not file_path:
        return

    img = cv2.imread(file_path)
    if img is None:
        messagebox.showerror("Error", "Could not read the image.")
        return

    preds = model_module.predict_emotions(img, return_debug=False)

    if hasattr(model_module, "draw_predictions"):
        vis = model_module.draw_predictions(img, preds, show_conf=True, show_raw=False, draw_ellipse=False)
    else:
        vis = img.copy()
        if preds:
            p = preds[0]
            x1, y1, x2, y2 = p["bbox"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis, p["label"], (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Show the result in OpenCV window
    cv2.imshow("Image Emotion Result (Press any key to close)", vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# -----------------------------
# Tkinter GUI
# -----------------------------
root = tk.Tk()
root.title("Cute Emotion Detector 💛")
root.geometry("520x360")
root.resizable(False, False)

# Welcome page elements
title = tk.Label(root, text="Hello there😄💛", font=("Arial", 22, "bold"))
title.pack(pady=15)

subtitle = tk.Label(
    root,
    text="Pick how you want to detect your emotion today ✨\n"
         "I promise I’ll try my best 🤍",
    font=("Arial", 12),
    justify="center"
)
subtitle.pack(pady=10)

btn_frame = tk.Frame(root)
btn_frame.pack(pady=20)

btn1 = tk.Button(
    btn_frame,
    text="1) Live Camera — Model 1 (Stable DIP)",
    width=40,
    height=2,
    command=lambda: run_camera(model1, "Model 1 - Stable DIP")
)
btn1.pack(pady=6)

btn2 = tk.Button(
    btn_frame,
    text="2) Live Camera — Model 2 (emotion-detector2)",
    width=40,
    height=2,
    command=lambda: run_camera(model2, "Model 2 - emotion-detector2")
)
btn2.pack(pady=6)

btn3 = tk.Button(
    btn_frame,
    text="3) Upload an Image 📷 → Detect",
    width=40,
    height=2,
    command=lambda: run_image_upload(model1)  # you can switch to model2 if you want
)
btn3.pack(pady=6)

info = tk.Label(
    root,
    text="Tip: Press ESC to close the camera window.",
    font=("Arial", 10),
    fg="gray"
)
info.pack(side="bottom", pady=10)

root.mainloop()
