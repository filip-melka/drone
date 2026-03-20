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

COOLDOWN = 2.0
MOVE_CM = 30
GESTURE_HOLD_FRAMES = 5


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
            up = self._fingers_up(lms, handedness)
            gesture = self._classify(up, lms, handedness)

        return gesture, frame

    def _draw_landmarks(self, frame, lms):
        h, w = frame.shape[:2]
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
        for a, b in _HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
        for pt in pts:
            cv2.circle(frame, pt, 4, (255, 0, 0), -1)

    def _fingers_up(self, lms, handedness):
        # Tip and PIP landmark indices: [thumb_tip=4, index_tip=8, middle_tip=12, ring_tip=16, pinky_tip=20]
        # PIP indices:                  [thumb_ip=3,  index_pip=6, middle_pip=10, ring_pip=14, pinky_pip=18]
        index  = lms[8].y  < lms[6].y
        middle = lms[12].y < lms[10].y
        ring   = lms[16].y < lms[14].y
        pinky  = lms[20].y < lms[18].y

        # Thumb: tip extends left for Right hand, right for Left hand
        if handedness == "Right":
            thumb = lms[4].x < lms[3].x
        else:
            thumb = lms[4].x > lms[3].x

        return [thumb, index, middle, ring, pinky]

    def _classify(self, up, lms, handedness):
        thumb, index, middle, ring, pinky = up

        fingers_count = sum([index, middle, ring, pinky])
        any_finger = index or middle or ring or pinky

        # Open Palm: all 5
        if thumb and index and middle and ring and pinky:
            return "open_palm"

        # Fist / Thumb Left / Thumb Right: no fingers up
        if not any_finger:
            wrist_x = lms[0].x
            thumb_tip_x = lms[4].x
            # Index MCP (knuckle) as reference for "how far is thumb extended"
            index_mcp_x = lms[5].x
            # Threshold: thumb must extend noticeably past the wrist/index-MCP midpoint
            midpoint_x = (wrist_x + index_mcp_x) / 2
            extension = abs(thumb_tip_x - midpoint_x)
            # If thumb barely moves, treat as a pure fist → land
            if extension < 0.08:
                return "fist"
            # For right hand: thumb left = tip.x < midpoint; flip for left hand
            if handedness == "Right":
                if thumb_tip_x < midpoint_x:
                    return "thumb_left"
                else:
                    return "thumb_right"
            else:  # Left hand (mirrored in camera)
                if thumb_tip_x > midpoint_x:
                    return "thumb_left"
                else:
                    return "thumb_right"

        # Rock On: index + pinky only
        if index and not middle and not ring and pinky:
            return "rock_on"

        # Four fingers: index + middle + ring + pinky
        if index and middle and ring and pinky:
            return "four_fingers"

        # Three fingers: index + middle + ring
        if index and middle and ring and not pinky:
            return "three_fingers"

        # Peace / V: index + middle
        if index and middle and not ring and not pinky:
            return "peace"

        # Index only
        if index and not middle and not ring and not pinky:
            return "index_only"

        # Pinky only
        if not index and not middle and not ring and pinky:
            return "pinky_only"

        return None


class DroneController:
    def __init__(self):
        self.tello = Tello()
        self.detector = GestureDetector()
        self.is_airborne = False
        self.command_in_progress = False
        self.last_command_time = 0.0
        self.gesture_history = deque(maxlen=GESTURE_HOLD_FRAMES)
        self.current_gesture = None
        self.battery = 0
        self.frame_count = 0

    def run(self):
        self.tello.connect()
        self.tello.set_video_fps(Tello.FPS_15)
        self.tello.streamoff()
        self.tello.streamon()
        self.battery = self.tello.get_battery()
        frame_read = self.tello.get_frame_read()

        try:
            while True:
                frame = frame_read.frame
                if frame is None:
                    continue

                self.frame_count += 1
                if self.frame_count % 30 == 0:
                    try:
                        self.battery = self.tello.get_battery()
                    except Exception:
                        pass

                gesture, annotated = self.detector.process(frame)
                self.gesture_history.append(gesture)

                # Confirm gesture only if all recent frames agree
                if (
                    len(self.gesture_history) == GESTURE_HOLD_FRAMES
                    and all(g == gesture for g in self.gesture_history)
                    and gesture is not None
                ):
                    confirmed = gesture
                else:
                    confirmed = None

                if confirmed and confirmed != self.current_gesture:
                    self.current_gesture = confirmed
                    self._execute(confirmed)
                elif not confirmed:
                    self.current_gesture = None

                self._draw_overlay(annotated, gesture, confirmed)
                cv2.imshow("Tello Gesture Control", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" "):
                    self._emergency_land()
        finally:
            self._cleanup()

    def _execute(self, gesture):
        now = time.time()
        if self.command_in_progress:
            return
        if now - self.last_command_time < COOLDOWN:
            return

        self.last_command_time = now

        if gesture == "open_palm":
            if not self.is_airborne:
                self.tello.takeoff()
                self.is_airborne = True
            return

        if gesture == "fist":
            if self.is_airborne:
                self.tello.land()
                self.is_airborne = False
            return

        if not self.is_airborne:
            return  # Don't execute any move/flip/spin when grounded

        if gesture == "index_only":
            self.tello.move_up(MOVE_CM)
        elif gesture == "pinky_only":
            self.tello.move_down(MOVE_CM)
        elif gesture == "peace":
            self.tello.move_forward(MOVE_CM)
        elif gesture == "three_fingers":
            self.tello.move_back(MOVE_CM)
        elif gesture == "thumb_left":
            self.tello.move_left(MOVE_CM)
        elif gesture == "thumb_right":
            self.tello.move_right(MOVE_CM)
        elif gesture == "rock_on":
            flip_fn = random.choice([
                self.tello.flip_forward,
                self.tello.flip_back,
                self.tello.flip_left,
                self.tello.flip_right,
            ])
            self._run_blocking(flip_fn)
        elif gesture == "four_fingers":
            self._run_blocking(lambda: self.tello.rotate_clockwise(360))

    def _emergency_land(self):
        """Bypass all guards and land immediately."""
        self.command_in_progress = False
        if self.is_airborne:
            try:
                self.tello.land()
            except Exception:
                pass
            self.is_airborne = False
        self.gesture_history.clear()
        self.current_gesture = None

    def _run_blocking(self, fn):
        self.command_in_progress = True

        def task():
            try:
                fn()
            finally:
                self.command_in_progress = False

        t = threading.Thread(target=task, daemon=True)
        t.start()

    def _draw_overlay(self, frame, raw_gesture, confirmed_gesture):
        h, w = frame.shape[:2]

        # Battery
        cv2.putText(
            frame, f"Battery: {self.battery}%",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
        )

        # Airborne status
        status = "AIRBORNE" if self.is_airborne else "GROUNDED"
        color = (0, 255, 0) if self.is_airborne else (0, 0, 255)
        cv2.putText(
            frame, status,
            (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2,
        )

        # Raw detected gesture
        if raw_gesture:
            cv2.putText(
                frame, f"Detected: {raw_gesture}",
                (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2,
            )

        # Confirmed gesture (held for GESTURE_HOLD_FRAMES)
        if confirmed_gesture:
            cv2.putText(
                frame, f"CMD: {confirmed_gesture}",
                (10, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2,
            )

        # Emergency stop hint
        cv2.putText(
            frame, "SPACE: Emergency Land",
            (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
        )

        # Command in progress indicator
        if self.command_in_progress:
            cv2.putText(
                frame, "IN PROGRESS...",
                (w - 220, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2,
            )

    def _cleanup(self):
        try:
            self.tello.streamoff()
        except Exception:
            pass
        if self.is_airborne:
            try:
                self.tello.land()
            except Exception:
                pass
        try:
            self.tello.end()
        except Exception:
            pass
        cv2.destroyAllWindows()


def main():
    controller = DroneController()
    controller.run()


if __name__ == "__main__":
    main()
