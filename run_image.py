import cv2
from emotion_model import predict_emotions, draw_predictions

img = cv2.imread("test.jpg")
if img is None:
    raise ValueError("Image not found")

preds = predict_emotions(img)
out = draw_predictions(img, preds)

cv2.imshow("Emotion Detection", out)
cv2.waitKey(0)
cv2.destroyAllWindows()
