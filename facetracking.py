import cv2
import numpy as np
import pyfirmata
from cvzone.FaceDetectionModule import FaceDetector
import time
from filterpy.kalman import KalmanFilter, ExtendedKalmanFilter
from filterpy.monte_carlo import systematic_resample
from numpy.random import uniform, normal, choice
from scipy.stats import norm

# --- 1. Filter Selection and Global Setup ---

# !!! CHOOSE MODE HERE !!!
# Options: 'RAW', 'LPF', 'KF', 'EKF', 'PF'
FILTER_MODE = 'EKF' 

# Camera and Screen Setup
ws, hs = 1280, 720
center_x, center_y = ws // 2, hs // 2

cap = cv2.VideoCapture(0)
cap.set(3, ws)
cap.set(4, hs)
if not cap.isOpened():
    print("Camera couldn't Access!!!")
    exit()

# Arduino (PyFirmata) Setup
port = "COM5"  
try:
    board = pyfirmata.Arduino(port)
    # Servos now correctly assigned to D9 and D10
    servo_pinX = board.get_pin('d:9:s')
    servo_pinY = board.get_pin('d:10:s')
    print(f"Connected to {port}. Current Mode: {FILTER_MODE}. Servos on D9/D10.")
except Exception as e:
    print(f"FATAL ERROR: Could not open port '{port}'. Check port number and Firmata upload.")
    exit()

detector = FaceDetector()
servoPos = [90, 90]

# --- GLOBAL TIME STEP DEFINITION ---
# This fixes the NameError for PF mode.
dt = 1/30.0 

# --- 2. Filter-Specific Initialization ---

# A. LPF Variables
alpha = 0.2
fx_filtered_lpf, fy_filtered_lpf = center_x, center_y

# B. KF/EKF Initialization
if FILTER_MODE in ['KF', 'EKF']:
    
    if FILTER_MODE == 'KF':
        f = KalmanFilter(dim_x=4, dim_z=2)
    else: # EKF
        f = ExtendedKalmanFilter(dim_x=4, dim_z=2)

    f.x = np.array([[center_x, center_y, 0., 0.]]).T 
    f.F = np.array([[1, 0, dt, 0],
                    [0, 1, 0, dt],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1]]) 
    f.H = np.array([[1., 0, 0, 0],
                    [0, 1., 0, 0]]) 
    f.P *= 1000. 
    f.R = np.diag([10., 10.]) 
    f.Q = np.diag([.05, .05, .1, .1]) 

    def Hx(x):
        return f.H @ x 

    def HJacobian(x):
        return f.H 

# C. PF Initialization
elif FILTER_MODE == 'PF':
    N = 500 
    motion_noise = 25 
    measurement_noise = 50 
    
    def particle_predict(particles, dt):
        particles[:, 0] += normal(0, motion_noise, N)
        particles[:, 1] += normal(0, motion_noise, N)
        particles[:, 0] = np.clip(particles[:, 0], 0, ws - 1)
        particles[:, 1] = np.clip(particles[:, 1], 0, hs - 1)

    def particle_weight(particles, measurement):
        dist = np.linalg.norm(particles - measurement, axis=1)
        weights = norm.pdf(dist, 0, measurement_noise)
        weights += 1.e-300 
        return weights

    particles = np.zeros((N, 2), dtype=np.float32) 
    particles[:, 0] = uniform(center_x - 100, center_x + 100, N)
    particles[:, 1] = uniform(center_y - 100, center_y + 100, N)
    weights = np.ones(N) / N


# --- 3. Main Tracking Loop ---
while True:
    t_start = time.time() 
    success, img = cap.read()
    if not success: break
    
    fx_output, fy_output = center_x, center_y
    target_found = False

    # 3.1. Prediction Step
    if FILTER_MODE in ['KF', 'EKF']:
        f.predict() 
    elif FILTER_MODE == 'PF':
        # dt is now defined globally
        particle_predict(particles, dt) 
        
    img, bboxs = detector.findFaces(img, draw=False)
    
    # 3.2. Correction/Update Step
    if bboxs:
        target_found = True
        fx_raw, fy_raw = bboxs[0]["center"][0], bboxs[0]["center"][1]
        measurement = np.array([fx_raw, fy_raw])
        
        if FILTER_MODE == 'RAW':
            fx_output, fy_output = fx_raw, fy_raw
            
        elif FILTER_MODE == 'LPF':
            fx_filtered_lpf = int(alpha * fx_raw + (1 - alpha) * fx_filtered_lpf)
            fy_filtered_lpf = int(alpha * fy_raw + (1 - alpha) * fy_filtered_lpf)
            fx_output, fy_output = fx_filtered_lpf, fy_filtered_lpf

        elif FILTER_MODE == 'KF':
            f.update(measurement)
            fx_output = int(f.x[0, 0])
            fy_output = int(f.x[1, 0])
            
        elif FILTER_MODE == 'EKF':
            f.update(measurement, HJacobian, Hx)
            fx_output = int(f.x[0, 0])
            fy_output = int(f.x[1, 0])

        elif FILTER_MODE == 'PF':
            weights = particle_weight(particles, measurement)
            fx_output = np.sum(particles[:, 0] * weights)
            fy_output = np.sum(particles[:, 1] * weights)
            if 1. / np.sum(weights**2) < N / 2:
                indices = systematic_resample(weights)
                particles = particles[indices]
                weights.fill(1.0 / N)

    # 3.3. Coasting (Using Prediction when target is lost)
    else: 
        if FILTER_MODE in ['KF', 'EKF']:
            fx_output = int(f.x[0, 0])
            fy_output = int(f.x[1, 0])
        elif FILTER_MODE == 'PF':
            fx_output = np.sum(particles[:, 0] * weights)
            fy_output = np.sum(particles[:, 1] * weights)
        
    fx_output, fy_output = int(fx_output), int(fy_output)

    # 3.4. Servo Control and Mapping
    servoX = np.clip(np.interp(fx_output, [0, ws], [180, 0]), 0, 180)
    servoY = np.clip(np.interp(fy_output, [0, hs], [180, 0]), 0, 180)

    servo_pinX.write(servoX)
    servo_pinY.write(servoY)
    
    # --- 3.5. Visual Feedback and Metrics (FIXED OVERLAP) ---
    
    fps = int(1 / (time.time() - t_start))
    color = (0, 255, 0) if target_found else (0, 0, 255)
    servo_color = (255, 0, 0) # Blue 
    
    cv2.circle(img, (fx_output, fy_output), 15, color, cv2.FILLED)
    
    # 1. Status/FPS (Y=50)
    status_text = f"{FILTER_MODE} | FPS: {fps}"
    cv2.putText(img, status_text, (50, 50), cv2.FONT_HERSHEY_PLAIN, 2, color, 2)

    # 2. Servo X Position (Y=100)
    cv2.putText(img, f'Servo X: {int(servoX)} deg', (50, 100), cv2.FONT_HERSHEY_PLAIN, 2, servo_color, 2)

    # 3. Servo Y Position (Y=150)
    cv2.putText(img, f'Servo Y: {int(servoY)} deg', (50, 150), cv2.FONT_HERSHEY_PLAIN, 2, servo_color, 2)

    cv2.imshow(f"Tracking: {FILTER_MODE}", img)
    
    if cv2.waitKey(1) & 0xFF == ord('q'): break

# --- 4. Cleanup ---
cap.release()
cv2.destroyAllWindows()
servo_pinX.write(90)
servo_pinY.write(90)
board.exit() 
print(f"System shut down. Final Mode: {FILTER_MODE}")