import cv2
import dlib
import mediapipe as mp
import time
import sys
import numpy as np
import pyautogui
import screen_brightness_control as sbc
import pyttsx3
import pytesseract
from PIL import ImageGrab
from imutils import face_utils
from scipy.spatial import distance
import math

def clear_screen():
    """Clear console screen"""
    import os
    os.system('cls' if os.name == 'nt' else 'clear')

def display_menu():
    """Display main menu"""
    clear_screen()
    print("=" * 60)
    print("  COMPUTER VISION CONTROL SYSTEM")
    print("=" * 60)
    print("\n[1] Drowsiness Detection System")
    print("    - Eye tracking with EAR calculation")
    print("    - Drowsy alert with screen reading")
    print("    - Speech notifications")
    print("\n[2] Hand Gesture Control System")
    print("    - Zoom In/Out (Pinch gestures)")
    print("    - Brightness Control (Open hand/Fist)")
    print("    - Scroll Up/Down (Index fingers)")
    print("\n[3] Run Both Systems (Dual Mode - RECOMMENDED)")
    print("    - Both systems in ONE window")
    print("    - Full screen reading (WORKING)")
    print("\n[0] Exit")
    print("=" * 60)

def run_drowsiness_detection():
    """Run drowsiness detection system"""
    print("\n🟢 Starting Drowsiness Detection System...")
    print("Press 'q' to quit\n")
    time.sleep(1)
    
    try:
        import eyes
        eyes.main()
    except Exception as e:
        print(f"Error in Drowsiness Detection: {e}")
    finally:
        cv2.destroyAllWindows()

def run_hand_gesture_control():
    """Run hand gesture control system"""
    print("\n🟢 Starting Hand Gesture Control System...")
    print("Press 'ESC' to quit\n")
    time.sleep(1)
    
    try:
        import handgesture
        handgesture.main()
    except Exception as e:
        print(f"Error in Hand Gesture Control: {e}")
    finally:
        cv2.destroyAllWindows()

def run_dual_mode():
    """Run both systems with shared camera - EXACT WORKING SCREEN READING"""
    print("\n🟢 Starting DUAL MODE - Both Systems...")
    print("Press 'q' to quit\n")
    time.sleep(1)
    
    # --- CONFIGURATION (from your working code) ---
    EYE_AR_THRESH = 0.22
    EYE_AR_CONSEC_FRAMES = 20
    COUNTER = 0
    
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    
    # Initialize engine ONCE at start (like your working code)
    engine = pyttsx3.init()
    
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
    (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
    
    def eye_aspect_ratio(eye):
        A = distance.euclidean(eye[1], eye[5])
        B = distance.euclidean(eye[2], eye[4])
        C = distance.euclidean(eye[0], eye[3])
        ear = (A + B) / (2.0 * C)
        return ear
    
    def read_screen_content():
        """EXACT COPY of your working read_screen_content function"""
        print("📖 Reading screen...")
        # Capture the full screen (EXACTLY like your working code)
        img = ImageGrab.grab()
        img_np = np.array(img)
        
        # OCR to get text (EXACTLY like your working code)
        text = pytesseract.image_to_string(img_np)
        
        print(f"📄 Text length: {len(text)} characters")
        print(f"📝 First 100 chars: {text[:100]}")
        
        if text.strip() != "":
            engine.say(text)
            engine.runAndWait()
            print("✅ Screen reading completed")
        else:
            print("⚠️ No text found")
            engine.say("Wake up! You seem sleepy.")
            engine.runAndWait()
    
    # Hand gesture setup
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)
    mp_drawing = mp.solutions.drawing_utils
    
    SCROLL_SPEED = 25
    ZOOM_COOLDOWN = 0.7
    BRIGHTNESS_COOLDOWN = 0.4
    SCROLL_COOLDOWN = 0.15
    GESTURE_HOLD_TIME = 0.3
    PINCH_THRESHOLD = 0.35
    OPEN_PINCH_THRESHOLD = 0.55
    
    current_gesture = None
    gesture_start_time = 0
    last_zoom_time = last_bright_time = last_scroll_time = 0
    detected_label = "None"
    pinch_ratio_history = []
    SMOOTH_WINDOW = 5
    
    def get_landmarks(frame, handLms):
        h, w, _ = frame.shape
        return [(int(lm.x * w), int(lm.y * h)) for lm in handLms.landmark]
    
    def dist(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])
    
    def count_fingers(lm):
        tips = [8, 12, 16, 20]
        pip = [6, 10, 14, 18]
        count = sum(lm[t][1] < lm[p][1] for t, p in zip(tips, pip))
        count += lm[4][0] > lm[3][0]
        return count
    
    def is_fist(lm):
        tips = [8, 12, 16, 20]
        pip = [6, 10, 14, 18]
        fingers_folded = all(lm[t][1] > lm[p][1] for t, p in zip(tips, pip))
        thumb_in = lm[4][0] < lm[3][0]
        return fingers_folded and thumb_in
    
    def is_index_up(lm):
        return lm[8][1] < lm[6][1] and all(lm[t][1] > lm[p][1] for t, p in zip([12,16,20], [10,14,18]))
    
    def is_index_middle_up(lm):
        return (lm[8][1] < lm[6][1]) and (lm[12][1] < lm[10][1]) and all(lm[t][1] > lm[p][1] for t, p in zip([16,20], [14,18]))
    
    def smooth_pinch_ratio(new_ratio):
        pinch_ratio_history.append(new_ratio)
        if len(pinch_ratio_history) > SMOOTH_WINDOW:
            pinch_ratio_history.pop(0)
        return sum(pinch_ratio_history) / len(pinch_ratio_history)
    
    def is_pinching(lm):
        pinch_dist = dist(lm[4], lm[8])
        hand_width = dist(lm[0], lm[5])
        raw_pinch_ratio = pinch_dist / hand_width
        pinch_ratio = smooth_pinch_ratio(raw_pinch_ratio)
        fingers_extended = count_fingers(lm)
        return pinch_ratio < PINCH_THRESHOLD and fingers_extended == 2
    
    def is_open_pinching(lm):
        pinch_dist = dist(lm[4], lm[8])
        hand_width = dist(lm[0], lm[5])
        raw_pinch_ratio = pinch_dist / hand_width
        pinch_ratio = smooth_pinch_ratio(raw_pinch_ratio)
        fingers_extended = count_fingers(lm)
        return fingers_extended == 2 and pinch_ratio > OPEN_PINCH_THRESHOLD + 0.05
    
    def brightness_level(lm):
        pinch_dist = dist(lm[4], lm[8])
        return np.interp(pinch_dist, [30, 220], [0, 100])
    
    # --- CAMERA LOOP (EXACTLY like your working code) ---
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Error: Could not open camera!")
        return
    
    print("✅ Camera initialized")
    print("📺 Using EXACT working screen reading code")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # --- EYE DETECTION (EXACTLY like your working code) ---
        rects = detector(gray, 0)
        
        for rect in rects:
            shape = predictor(gray, rect)
            shape = face_utils.shape_to_np(shape)
            
            leftEye = shape[lStart:lEnd]
            rightEye = shape[rStart:rEnd]
            
            leftEAR = eye_aspect_ratio(leftEye)
            rightEAR = eye_aspect_ratio(rightEye)
            ear = (leftEAR + rightEAR) / 2.0
            
            # Smooth EAR using simple moving average (EXACTLY like your working code)
            ear = (ear + leftEAR + rightEAR) / 3.0
            
            # Draw eyes for visualization
            leftHull = cv2.convexHull(leftEye)
            rightHull = cv2.convexHull(rightEye)
            cv2.drawContours(frame, [leftHull], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [rightHull], -1, (0, 255, 0), 1)
            
            cv2.putText(frame, f"EAR: {ear:.2f}", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # --- DROWSINESS DETECTION (EXACTLY like your working code) ---
            if ear < EYE_AR_THRESH:
                COUNTER += 1
                cv2.putText(frame, f"Drowsy: {COUNTER}/{EYE_AR_CONSEC_FRAMES}", (10, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                
                if COUNTER >= EYE_AR_CONSEC_FRAMES:
                    cv2.putText(frame, "😴 Drowsy! Reading screen...", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    print(f"⚠️ DROWSY DETECTED! Counter: {COUNTER}")
                    read_screen_content()
                    
                    # Reset counter after reading (important!)
                    COUNTER = 0
            else:
                COUNTER = 0
                cv2.putText(frame, "😎 Awake", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # --- HAND GESTURE PROCESSING ---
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
                        detected_label = "⬆️ Zoom In"
                        last_zoom_time = current_time
                    elif current_gesture == "open_pinch" and (current_time - last_zoom_time) > ZOOM_COOLDOWN:
                        pyautogui.hotkey('ctrl', '-')
                        detected_label = "⬇️ Zoom Out"
                        last_zoom_time = current_time
                    elif current_gesture == "fist" and (current_time - last_bright_time) > BRIGHTNESS_COOLDOWN:
                        try:
                            b = sbc.get_brightness(display=0)[0]
                            sbc.set_brightness(max(b - 12, 0))
                            detected_label = "🔅 Brightness Down"
                            last_bright_time = current_time
                        except Exception:
                            detected_label = "Brightness Err"
                    elif current_gesture == "index" and (current_time - last_scroll_time) > SCROLL_COOLDOWN:
                        pyautogui.scroll(SCROLL_SPEED)
                        detected_label = "⬆️ Scroll Up"
                        last_scroll_time = current_time
                    elif current_gesture == "index_middle" and (current_time - last_scroll_time) > SCROLL_COOLDOWN:
                        pyautogui.scroll(-SCROLL_SPEED)
                        detected_label = "⬇️ Scroll Down"
                        last_scroll_time = current_time
        
        cv2.putText(frame, f"GESTURE: {detected_label}", (10, frame.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow("DUAL MODE - Press 'q' to quit", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("🛑 Dual Mode Stopped")

def main():
    """Main entry point"""
    while True:
        display_menu()
        
        try:
            choice = input("\nEnter your choice (0-3): ").strip()
            
            if choice == '1':
                run_drowsiness_detection()
                input("\nPress Enter to return to menu...")
                
            elif choice == '2':
                run_hand_gesture_control()
                input("\nPress Enter to return to menu...")
                
            elif choice == '3':
                run_dual_mode()
                input("\nPress Enter to return to menu...")
                
            elif choice == '0':
                print("\n👋 Exiting... Thank you!")
                sys.exit(0)
                
            else:
                print("\n❌ Invalid choice! Please select 0-3.")
                time.sleep(2)
                
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted! Exiting...")
            sys.exit(0)
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
            time.sleep(2)

if __name__ == "__main__":
    main()
