import cv2
import dlib
import pyttsx3
import numpy as np
import pytesseract
from PIL import ImageGrab
from imutils import face_utils
from scipy.spatial import distance

# --- CONFIGURATION ---
EYE_AR_THRESH = 0.22        # Lower threshold for drowsiness
EYE_AR_CONSEC_FRAMES = 20   # Number of consecutive frames to trigger
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def eye_aspect_ratio(eye):
    """Calculate Eye Aspect Ratio"""
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

def read_screen_content():
    """Capture and read screen content"""
    print("📖 Reading screen content...")
    try:
        # Capture the full screen
        img = ImageGrab.grab()
        img_np = np.array(img)

        # OCR to get text
        text = pytesseract.image_to_string(img_np)
        print(f"📄 Detected text length: {len(text)} characters")
        
        if text.strip() != "":
            # Initialize engine for each call to avoid issues
            engine = pyttsx3.init()
            engine.setProperty("rate", 180)
            
            # Read first 500 characters to avoid very long speech
            text_to_read = text[:500]
            print(f"🔊 Speaking: {text_to_read[:100]}...")
            
            engine.say("You seem sleepy. Reading screen content.")
            engine.say(text_to_read)
            engine.runAndWait()
        else:
            print("⚠️ No text found on screen")
            engine = pyttsx3.init()
            engine.say("Wake up! You seem sleepy.")
            engine.runAndWait()
    except Exception as e:
        print(f"❌ Error reading screen: {e}")

def main():
    """Main function for drowsiness detection"""
    print("🟢 Starting Drowsiness Detection System...")
    print("Press 'q' to quit\n")
    
    # --- INITIALIZE ---
    COUNTER = 0
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
    
    (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
    
    # --- CAMERA LOOP ---
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Error: Could not open camera!")
        return
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Error: Could not read frame!")
            break
    
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = detector(gray, 0)
    
        for rect in rects:
            shape = predictor(gray, rect)
            shape = face_utils.shape_to_np(shape)
    
            leftEye = shape[lStart:lEnd]
            rightEye = shape[rStart:rEnd]
    
            leftEAR = eye_aspect_ratio(leftEye)
            rightEAR = eye_aspect_ratio(rightEye)
            ear = (leftEAR + rightEAR) / 2.0
    
            # Smooth EAR using simple moving average
            ear = (ear + leftEAR + rightEAR) / 3.0
    
            # Draw eyes for visualization (optional)
            leftHull = cv2.convexHull(leftEye)
            rightHull = cv2.convexHull(rightEye)
            cv2.drawContours(frame, [leftHull], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [rightHull], -1, (0, 255, 0), 1)
            
            # Display EAR value
            cv2.putText(frame, f"EAR: {ear:.2f}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
            # --- DROWSINESS DETECTION ---
            if ear < EYE_AR_THRESH:
                COUNTER += 1
                cv2.putText(frame, f"Drowsy Count: {COUNTER}", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                print(f"⚠️ Drowsy frame {COUNTER}, EAR = {ear:.2f}")
                
                if COUNTER >= EYE_AR_CONSEC_FRAMES:
                    cv2.putText(frame, "😴 Drowsy! Reading screen...", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    # Read screen content
                    read_screen_content()
                    
                    # Reset counter after alert
                    COUNTER = 0
            else:
                COUNTER = 0
                cv2.putText(frame, "😎 Awake", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
        cv2.imshow("Drowsiness Monitor - Press 'q' to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("🛑 Drowsiness Detection Stopped")

if __name__ == "__main__":
    main()
