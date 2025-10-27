import cv2
import mediapipe as mp
import pyautogui
import time
import math
import screen_brightness_control as sbc
import numpy as np

# ===== Settings =====
SCROLL_SPEED = 8
ZOOM_COOLDOWN = 0.7
BRIGHTNESS_COOLDOWN = 0.4
SCROLL_COOLDOWN = 0.3
GESTURE_HOLD_TIME = 0.5
PINCH_THRESHOLD = 0.35
OPEN_PINCH_THRESHOLD = 0.55

# Initialize mediapipe hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# Variables to track gestures and timing
current_gesture = None
gesture_start_time = 0
last_zoom_time = last_bright_time = last_scroll_time = 0
detected_label = "None"

# For smoothing pinch ratio
pinch_ratio_history = []
SMOOTH_WINDOW = 5

def smooth_pinch_ratio(new_ratio, window=SMOOTH_WINDOW):
    """Smooth the pinch ratio for stable detection"""
    pinch_ratio_history.append(new_ratio)
    if len(pinch_ratio_history) > window:
        pinch_ratio_history.pop(0)
    return sum(pinch_ratio_history) / len(pinch_ratio_history)

def get_landmarks(frame, handLms):
    """Extract hand landmarks as pixel coordinates"""
    h, w, _ = frame.shape
    return [(int(lm.x * w), int(lm.y * h)) for lm in handLms.landmark]

def distance(a, b):
    """Calculate Euclidean distance between two points"""
    return math.hypot(a[0] - b[0], a[1] - b[1])

def count_fingers(lm):
    """Count number of extended fingers"""
    tips = [8, 12, 16, 20]
    pip = [6, 10, 14, 18]
    count = sum(lm[t][1] < lm[p][1] for t, p in zip(tips, pip))
    count += lm[4][0] > lm[3][0]  # Thumb for flipped image
    return count

def is_fist(lm):
    """Detect fist gesture"""
    tips = [8, 12, 16, 20]
    pip = [6, 10, 14, 18]
    fingers_folded = all(lm[t][1] > lm[p][1] for t, p in zip(tips, pip))
    thumb_in = lm[4][0] < lm[3][0]
    return fingers_folded and thumb_in

def is_index_up(lm):
    """Detect index finger up (scroll up)"""
    return lm[8][1] < lm[6][1] and all(lm[t][1] > lm[p][1] for t, p in zip([12,16,20], [10,14,18]))

def is_index_middle_up(lm):
    """Detect index and middle finger up (scroll down)"""
    return (lm[8][1] < lm[6][1]) and (lm[12][1] < lm[10][1]) and all(lm[t][1] > lm[p][1] for t, p in zip([16,20], [14,18]))

def is_pinching(lm):
    """Detect pinch gesture (zoom in)"""
    pinch_dist = distance(lm[4], lm[8])
    hand_width = distance(lm[0], lm[5])
    raw_pinch_ratio = pinch_dist / hand_width
    pinch_ratio = smooth_pinch_ratio(raw_pinch_ratio)
    fingers_extended = count_fingers(lm)
    return pinch_ratio < PINCH_THRESHOLD and fingers_extended == 2

def is_open_pinching(lm):
    """Detect open pinch gesture (zoom out)"""
    pinch_dist = distance(lm[4], lm[8])
    hand_width = distance(lm[0], lm[5])
    raw_pinch_ratio = pinch_dist / hand_width
    pinch_ratio = smooth_pinch_ratio(raw_pinch_ratio)
    fingers_extended = count_fingers(lm)
    return fingers_extended == 2 and pinch_ratio > OPEN_PINCH_THRESHOLD + 0.05

def brightness_level(lm):
    """Map thumb-index distance to brightness 0-100"""
    pinch_dist = distance(lm[4], lm[8])
    hand_width = distance(lm[0], lm[5])
    return np.interp(pinch_dist, [30, 220], [0, 100])

def main():
    """Main function for hand gesture control"""
    global current_gesture, gesture_start_time, last_zoom_time, last_bright_time, last_scroll_time, detected_label, pinch_ratio_history
    
    # Reset variables
    current_gesture = None
    gesture_start_time = 0
    last_zoom_time = last_bright_time = last_scroll_time = 0
    detected_label = "None"
    pinch_ratio_history = []
    
    cap = cv2.VideoCapture(0)
    print("🟢 Hand Gesture Control Active...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        current_time = time.time()
        detected_label = "None"
        
        if results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
                lm = get_landmarks(frame, handLms)
                
                gesture = None
                if is_pinching(lm):
                    gesture = "pinch"
                elif is_open_pinching(lm):
                    gesture = "open_pinch"
                elif is_index_up(lm):
                    gesture = "index"
                elif is_index_middle_up(lm):
                    gesture = "index_middle"
                elif is_fist(lm):
                    gesture = "fist"
                else:
                    fingers = count_fingers(lm)
                    if fingers >= 4:
                        try:
                            brightness = int(brightness_level(lm))
                            if current_time - last_bright_time > BRIGHTNESS_COOLDOWN:
                                sbc.set_brightness(brightness)
                                detected_label = f"Brightness {brightness}%"
                                last_bright_time = current_time
                        except Exception:
                            detected_label = "Brightness Err"
                
                if gesture != current_gesture:
                    current_gesture = gesture
                    gesture_start_time = current_time
                elif current_gesture and (current_time - gesture_start_time) >= GESTURE_HOLD_TIME:
                    if current_gesture == "pinch" and (current_time - last_zoom_time) > ZOOM_COOLDOWN:
                        pyautogui.hotkey('ctrl', '+')
                        detected_label = "Zoom In"
                        last_zoom_time = current_time
                    elif current_gesture == "open_pinch" and (current_time - last_zoom_time) > ZOOM_COOLDOWN:
                        pyautogui.hotkey('ctrl', '-')
                        detected_label = "Zoom Out"
                        last_zoom_time = current_time
                    elif current_gesture == "fist" and (current_time - last_bright_time) > BRIGHTNESS_COOLDOWN:
                        try:
                            b = sbc.get_brightness(display=0)[0]
                            sbc.set_brightness(max(b - 12, 0))
                            detected_label = "Brightness Down"
                            last_bright_time = current_time
                        except Exception:
                            detected_label = "Brightness Err"
                    elif current_gesture == "index" and (current_time - last_scroll_time) > SCROLL_COOLDOWN:
                        pyautogui.scroll(SCROLL_SPEED)
                        detected_label = "Scroll Up"
                        last_scroll_time = current_time
                    elif current_gesture == "index_middle" and (current_time - last_scroll_time) > SCROLL_COOLDOWN:
                        pyautogui.scroll(-SCROLL_SPEED)
                        detected_label = "Scroll Down"
                        last_scroll_time = current_time
        
        cv2.putText(frame, f"Gesture: {detected_label}", (10, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
        cv2.imshow("Gesture Control: Zoom, Scroll, Brightness", frame)
        
        if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
