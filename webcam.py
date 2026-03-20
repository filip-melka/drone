import os
import random
import threading
import time
import urllib.request
from collections import deque

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from djitellopy import Tello

GESTURE_HOLD_FRAMES = 5
COOLDOWN = 2.0
MOVE_CM = 30

_HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


class GestureDetector:
    _MODEL_PATH = "hand_landmarker.task"
    _MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

    def __init__(self):
        if not os.path.exists(self._MODEL_PATH):
            print("Downloading hand landmarker model...")
            urllib.request.urlretrieve(self._MODEL_URL, self._MODEL_PATH)
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=self._MODEL_PATH),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._hands = mp_vision.HandLandmarker.create_from_options(options)

    def process(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._hands.detect(mp_image)

        gesture = None
        if result.hand_landmarks:
            lms = result.hand_landmarks[0]
            handedness = result.handedness[0][0].category_name
            self._draw_landmarks(frame, lms)
            up = self._fingers_up(lms)
            gesture = self._classify(up, lms, handedness)

        return gesture, frame

    def _draw_landmarks(self, frame, lms):
        h, w = frame.shape[:2]
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
        for a, b in _HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
        for pt in pts:
            cv2.circle(frame, pt, 4, (255, 0, 0), -1)

    def _fingers_up(self, lms):
        index  = lms[8].y  < lms[6].y
        middle = lms[12].y < lms[10].y
        ring   = lms[16].y < lms[14].y
        pinky  = lms[20].y < lms[18].y
        thumb  = lms[4].x  < lms[3].x
        return [thumb, index, middle, ring, pinky]

    def _classify(self, up, lms, handedness):
        thumb, index, middle, ring, pinky = up

        any_finger = index or middle or ring or pinky

        if thumb and index and middle and ring and pinky:
            return "open_palm"

        if not any_finger:
            wrist_x = lms[0].x
            thumb_tip_x = lms[4].x
            index_mcp_x = lms[5].x
            midpoint_x = (wrist_x + index_mcp_x) / 2
            extension = abs(thumb_tip_x - midpoint_x)
            if extension < 0.08:
                return "fist"
            if handedness == "Right":
                if thumb_tip_x < midpoint_x:
                    return "thumb_left"
                else:
                    return "thumb_right"
            else:
                if thumb_tip_x > midpoint_x:
                    return "thumb_left"
                else:
                    return "thumb_right"

        if index and not middle and not ring and pinky:
            return "rock_on"

        if index and middle and ring and pinky:
            return "four_fingers"

        if index and middle and ring and not pinky:
            return "three_fingers"

        if index and middle and not ring and not pinky:
            return "peace"

        if index and not middle and not ring and not pinky:
            return "index_only"

        if not index and not middle and not ring and pinky:
            return "pinky_only"

        return None


def main():
    tello = Tello()
    tello.connect()
    battery = tello.get_battery()

    detector = GestureDetector()
    cap = cv2.VideoCapture(0)

    gesture_history = deque(maxlen=GESTURE_HOLD_FRAMES)
    current_gesture = None
    is_airborne = False
    command_in_progress = False
    last_command_time = 0.0

    def run_blocking(fn):
        nonlocal command_in_progress
        command_in_progress = True
        def task():
            nonlocal command_in_progress
            try:
                fn()
            finally:
                command_in_progress = False
        threading.Thread(target=task, daemon=True).start()

    def execute(gesture):
        nonlocal is_airborne, command_in_progress, last_command_time
        now = time.time()
        if command_in_progress:
            return
        if now - last_command_time < COOLDOWN:
            return
        last_command_time = now

        if gesture == "open_palm" and not is_airborne:
            tello.takeoff()
            is_airborne = True
        elif gesture == "fist" and is_airborne:
            tello.land()
            is_airborne = False
        elif is_airborne:
            if gesture == "index_only":
                tello.move_up(MOVE_CM)
            elif gesture == "pinky_only":
                tello.move_down(MOVE_CM)
            elif gesture == "peace":
                tello.move_forward(MOVE_CM)
            elif gesture == "three_fingers":
                tello.move_back(MOVE_CM)
            elif gesture == "thumb_left":
                tello.move_left(MOVE_CM)
            elif gesture == "thumb_right":
                tello.move_right(MOVE_CM)
            elif gesture == "rock_on":
                flip_fn = random.choice([
                    tello.flip_forward, tello.flip_back,
                    tello.flip_left, tello.flip_right,
                ])
                run_blocking(flip_fn)
            elif gesture == "four_fingers":
                run_blocking(lambda: tello.rotate_clockwise(360))

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gesture, annotated = detector.process(frame)
            gesture_history.append(gesture)

            if (
                len(gesture_history) == GESTURE_HOLD_FRAMES
                and all(g == gesture for g in gesture_history)
                and gesture is not None
            ):
                confirmed = gesture
            else:
                confirmed = None

            if confirmed and confirmed != current_gesture:
                current_gesture = confirmed
                execute(confirmed)
            elif not confirmed:
                current_gesture = None

            h, w = annotated.shape[:2]
            cv2.putText(annotated, f"Battery: {battery}%",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            status = "AIRBORNE" if is_airborne else "GROUNDED"
            color = (0, 255, 0) if is_airborne else (0, 0, 255)
            cv2.putText(annotated, status,
                (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(annotated, "SPACE: Emergency Land",
                (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if gesture:
                cv2.putText(annotated, f"Detected: {gesture}",
                    (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
            if confirmed:
                cv2.putText(annotated, f"CMD: {confirmed}",
                    (10, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            if command_in_progress:
                cv2.putText(annotated, "IN PROGRESS...",
                    (w - 220, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

            cv2.imshow("Gesture Detection", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and is_airborne:
                command_in_progress = False
                try:
                    tello.land()
                except Exception:
                    pass
                is_airborne = False
                gesture_history.clear()
                current_gesture = None
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if is_airborne:
            try:
                tello.land()
            except Exception:
                pass
        try:
            tello.end()
        except Exception:
            pass


if __name__ == "__main__":
    main()
