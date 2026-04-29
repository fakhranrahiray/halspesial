import cv2
import mediapipe as mp
import numpy as np
import time
import os
import urllib.request
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==========================================
# 1. AUTO-DOWNLOAD MODEL
# ==========================================
model_path = 'face_landmarker.task'
if not os.path.exists(model_path):
    print("--- Mendownload model... ---")
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    urllib.request.urlretrieve(url, model_path)

# ==========================================
# 2. KONFIGURASI MEDIAPIPE
# ==========================================
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
LEFT_BROW = [70, 63, 105]
RIGHT_BROW = [336, 296, 334]

def get_eye_openness(eye_points):
    v1 = np.linalg.norm(eye_points[1] - eye_points[5])
    v2 = np.linalg.norm(eye_points[2] - eye_points[4])
    h = np.linalg.norm(eye_points[0] - eye_points[3])
    return (v1 + v2) / (2.0 * h)

def get_fatigue_score(landmarks, w, h):
    l_eye = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in LEFT_EYE])
    r_eye = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in RIGHT_EYE])
    l_brow = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in LEFT_BROW])
    r_brow = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in RIGHT_BROW])

    eye_open = (get_eye_openness(l_eye) + get_eye_openness(r_eye)) / 2
    brow_dist = abs(l_brow[1][1] - l_eye[2][1]) + abs(r_brow[1][1] - r_eye[2][1])

    score = 0
    if eye_open < 0.28: score += 2
    if eye_open < 0.22: score += 3
    if brow_dist < 35: score += 2
    return score, l_eye, r_eye

def draw_eye_box(frame, eye, color):
    x_min, y_min = np.min(eye, axis=0).astype(int) - 5
    x_max, y_max = np.max(eye, axis=0).astype(int) + 5
    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)

# ==========================================
# 3. RUNNING
# ==========================================
options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1)

smooth_score = 0
cap = cv2.VideoCapture(0)

# --- INI RAHASIANYA BIAR LAYAR BISA DIPERBESAR/DIPERKECIL ---
window_name = "Deteksi TUNDUH"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
# -----------------------------------------------------------

with FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        timestamp_ms = int(time.time() * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.face_landmarks:
            for face_landmarks in result.face_landmarks:
                score, left_eye, right_eye = get_fatigue_score(face_landmarks, w, h)
                smooth_score = (smooth_score * 0.7) + (score * 0.3)


                if smooth_score >= 4:
                    text, color = "TUNDUH PISAN, KUDU MOLOR", (0, 0, 255) # Merah
                elif smooth_score >= 2.5:
                    text, color = "Mulai Tunduh.. 😪", (0, 255, 255) # Kuning
                else:
                    text, color = "Mantap Waktunya GAWE", (0, 255, 0) # Hijau

                draw_eye_box(frame, left_eye, color)
                draw_eye_box(frame, right_eye, color)
                cv2.putText(frame, text, (30, 60), 
                            cv2.FONT_HERSHEY_DUPLEX, 1.2, color, 2)
        else:
            cv2.putText(frame, "Wajah tidak terdeteksi", (30, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Tampilkan video di jendela yang udah disetting tadi
        cv2.imshow(window_name, frame)
        
        # Tekan ESC atau 'q' untuk berhenti
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q') or key == ord('Q'):
            break

cap.release()
cv2.destroyAllWindows()