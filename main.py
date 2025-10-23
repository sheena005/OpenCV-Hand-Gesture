import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np

# Webcam
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# Hand detector
detector = HandDetector(detectionCon=0.7)

# Zoom variables
startDis = None
scale = 0
cx, cy = 320, 240

# Load image to zoom
img1 = cv2.imread("one.jpg")
if img1 is None:
    print("Image not found! Make sure 'one.jpg' is in the project folder.")
    exit()

while True:
    success, img = cap.read()
    if not success:
        continue

    # Find hands
    hands, img = detector.findHands(img)

    if len(hands) == 2:
        # Get centers of both hands
        hand1_center = hands[0]["center"]
        hand2_center = hands[1]["center"]

        # Calculate distance between hands
        length, info, img = detector.findDistance(hand1_center, hand2_center, img)

        if startDis is None:
            startDis = length  # initial distance

        # Zoom scale
        scale = int((length - startDis) // 2)
        cx, cy = info[4], info[5]  # midpoint between hands
    else:
        startDis = None

    # Resize and place the image
    h1, w1, _ = img1.shape
    newH = max(50, h1 + scale)  # minimum size 50x50
    newW = max(50, w1 + scale)

    resized = cv2.resize(img1, (newW, newH))

    # Compute placement coordinates (clip to frame size)
    x1 = max(0, cx - newW // 2)
    y1 = max(0, cy - newH // 2)
    x2 = min(1280, x1 + newW)
    y2 = min(720, y1 + newH)

    # Correct resized image size if at edges
    resized = resized[:y2 - y1, :x2 - x1]

    # Overlay resized image
    img[y1:y2, x1:x2] = resized

    cv2.imshow("Hand Zoom", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()