import cv2
import mediapipe as mp
import time
import os

# -------------------- SETUP --------------------

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# Folder for saving images
save_path = "captured_photos"
os.makedirs(save_path, exist_ok=True)

# Capture control
last_capture_time = 0
capture_delay = 2

# Countdown variables
countdown_active = False
countdown_start = 0
countdown_duration = 3

# -------------------- FINGER COUNT FUNCTION --------------------

def count_fingers(hand_landmarks):
    fingers = []
    tips = [4, 8, 12, 16, 20]

    # Thumb
    if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers
    for tip in tips[1:]:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers.count(1)

# -------------------- MAIN LOOP --------------------

img_count = 0

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    text = "Show palm to capture"
    current_time = time.time()

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(img, hand, mp_hands.HAND_CONNECTIONS)

        fingers = count_fingers(hand)

        # ✋ Start countdown when palm is shown
        if fingers == 5 and not countdown_active:
            countdown_active = True
            countdown_start = current_time

        # ⏳ Countdown logic
        if countdown_active:
            elapsed = current_time - countdown_start
            remaining = int(countdown_duration - elapsed)

            if remaining > 0:
                text = f"Capturing in {remaining}..."
                
                # BIG countdown display
                cv2.putText(img, str(remaining), (250, 250),
                            cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 0, 255), 5)

            else:
                # 📸 Take photo
                filename = os.path.join(save_path, f"photo_{img_count}.png")
                cv2.imwrite(filename, img)

                img_count += 1
                last_capture_time = current_time

                text = "Photo Saved!"
                countdown_active = False  # Reset countdown

    # Display instruction text
    cv2.putText(img, text, (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Gesture Photo App", img)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------- CLEANUP --------------------

cap.release()
cv2.destroyAllWindows()