import cv2
import mediapipe as mp
import pyautogui
import math
import time

pyautogui.FAILSAFE = False

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

draw = mp.solutions.drawing_utils

screen_w, screen_h = pyautogui.size()

cap = cv2.VideoCapture(0)

prev_x, prev_y = 0, 0
smooth = 5

dragging = False
last_click_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            lm = hand.landmark

            # fingers
            x1, y1 = int(lm[8].x * w), int(lm[8].y * h)   # index
            x2, y2 = int(lm[4].x * w), int(lm[4].y * h)   # thumb

            screen_x = int(lm[8].x * screen_w)
            screen_y = int(lm[8].y * screen_h)

            # smooth movement
            curr_x = prev_x + (screen_x - prev_x) / smooth
            curr_y = prev_y + (screen_y - prev_y) / smooth

            pyautogui.moveTo(curr_x, curr_y)
            prev_x, prev_y = curr_x, curr_y

            # distance between thumb & index
            distance = math.hypot(x2 - x1, y2 - y1)

            cv2.circle(frame, (x1, y1), 10, (0, 255, 255), -1)
            cv2.circle(frame, (x2, y2), 10, (0, 255, 0), -1)

            # =========================
            # CLICK + DRAG SYSTEM
            # =========================

            if distance < 30:
                if not dragging:
                    pyautogui.mouseDown()
                    dragging = True

            else:
                if dragging:
                    pyautogui.mouseUp()
                    dragging = False

                # normal click (anti spam)
                now = time.time()
                if now - last_click_time > 0.4:
                    pyautogui.click()
                    last_click_time = now

            # =========================
            # SCROLL GESTURE
            # =========================
            scroll_value = lm[8].y
            if scroll_value < 0.3:
                pyautogui.scroll(20)
            elif scroll_value > 0.7:
                pyautogui.scroll(-20)

    cv2.imshow("FINAL GESTURE CONTROL", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()