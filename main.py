import cv2
import mediapipe as mp
import numpy as np
from math import hypot

from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume


# ---------------- AUDIO CONTROL ---------------- #

devices = AudioUtilities.GetSpeakers()

interface = devices.Activate(
    IAudioEndpointVolume._iid_,
    CLSCTX_ALL,
    None
)

volume = cast(interface, POINTER(IAudioEndpointVolume))

volRange = volume.GetVolumeRange()

minVol = volRange[0]
maxVol = volRange[1]


# ---------------- MEDIAPIPE HANDS ---------------- #

mpHands = mp.solutions.hands

hands = mpHands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mpDraw = mp.solutions.drawing_utils


# ---------------- WEBCAM ---------------- #

cap = cv2.VideoCapture(0)

while True:

    success, img = cap.read()

    if not success:
        break

    # Flip image for mirror view
    img = cv2.flip(img, 1)

    # Convert BGR to RGB
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Process hand detection
    results = hands.process(imgRGB)

    lmList = []

    # Detect landmarks
    if results.multi_hand_landmarks:

        for handLms in results.multi_hand_landmarks:

            for id, lm in enumerate(handLms.landmark):

                h, w, c = img.shape

                cx = int(lm.x * w)
                cy = int(lm.y * h)

                lmList.append((id, cx, cy))

            # Draw hand landmarks
            mpDraw.draw_landmarks(
                img,
                handLms,
                mpHands.HAND_CONNECTIONS
            )

    # If hand detected
    if lmList:

        # Thumb tip
        x1, y1 = lmList[4][1], lmList[4][2]

        # Index finger tip
        x2, y2 = lmList[8][1], lmList[8][2]

        # Draw circles
        cv2.circle(img, (x1, y1), 10, (255, 0, 0), cv2.FILLED)
        cv2.circle(img, (x2, y2), 10, (255, 0, 0), cv2.FILLED)

        # Draw line
        cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 3)

        # Distance between fingers
        length = hypot(x2 - x1, y2 - y1)

        # Convert distance to volume
        vol = np.interp(length, [20, 200], [minVol, maxVol])

        # Set system volume
        volume.SetMasterVolumeLevel(vol, None)

        # Volume bar
        volBar = np.interp(length, [20, 200], [400, 150])

        # Volume percentage
        volPer = np.interp(length, [20, 200], [0, 100])

        # Draw volume bar outline
        cv2.rectangle(img, (50, 150), (85, 400), (0, 0, 255), 3)

        # Draw filled bar
        cv2.rectangle(
            img,
            (50, int(volBar)),
            (85, 400),
            (0, 0, 255),
            cv2.FILLED
        )

        # Display percentage
        cv2.putText(
            img,
            f'{int(volPer)} %',
            (35, 450),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            3
        )

    # Title
    cv2.putText(
        img,
        "Gesture Volume Control",
        (180, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        3
    )

    # Show window
    cv2.imshow("Gesture Volume Control", img)

    # Exit on Q key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# Release resources
cap.release()
cv2.destroyAllWindows()