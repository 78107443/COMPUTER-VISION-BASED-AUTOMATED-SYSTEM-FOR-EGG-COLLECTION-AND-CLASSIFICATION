
import cv2
import numpy as np
import time
import threading
from datetime import datetime
from flask import Flask, render_template, Response, request, jsonify
from tflite_runtime.interpreter import Interpreter
from gpiozero import Servo, OutputDevice
from gpiozero.pins.pigpio import PiGPIOFactory
 
app = Flask(__name__)
 
# ================= HARDWARE SETUP =================
try:
    factory = PiGPIOFactory()
    servo_large = Servo(18, pin_factory=factory,
                        min_pulse_width=0.45/1000,
                        max_pulse_width=2.5/1000)
    servo_small = Servo(17, pin_factory=factory,
                        min_pulse_width=0.45/1000,
                        max_pulse_width=2.5/1000)
    print("Servos Initialized (GPIO 17 & 18)")
except:
    print("pigpiod not running. Falling back to software PWM.")
    servo_large = Servo(18)
    servo_small = Servo(17)
 
conveyor = OutputDevice(27, active_high=True, initial_value=False)
light    = OutputDevice(22, active_high=True, initial_value=False)
 
# ================= STATE VARIABLES =================
counts     = {"clean_small": 0, "clean_large": 0, "dirty": 0}
event_logs = []
busy_lock  = threading.Lock()
system_busy = False
last_detection_time = 0
DETECTION_COOLDOWN  = 3.0
SQUARE_TOLERANCE    = 0.15
 
servo_large.value = -1
servo_small.value = -1
 
# ================= AI MODEL SETUP =================
MODEL_PATH           = "best_float32.tflite"
CLASS_NAMES          = ["clean egg", "dirty egg"]
CONF_THRESHOLD       = 0.50
DIRTY_CONF_THRESHOLD = 0.85
NMS_THRESHOLD        = 0.40
AREA_THRESHOLD       = 65000
 
# ================= HELPER FUNCTIONS =================
def add_log(msg):
    global event_logs
    ts = datetime.now().strftime("%H:%M:%S")
    event_logs.insert(0, f"[{ts}] {msg}")
    event_logs = event_logs[:10]
 
def release_busy():
    global system_busy
    time.sleep(1.0)
    with busy_lock:
        system_busy = False
 
# ================= SERVO CONTROL =================
def handle_servo(size):
    global counts
    if size == "large":
        counts["clean_large"] += 1
        add_log("Action: LARGE CLEAN EGG - Gate opening")
        time.sleep(5.0)
        for pos in np.linspace(-1.0, -0.5, num=10):
            servo_large.value = pos
            time.sleep(0.02)
        time.sleep(2.0)
        for pos in np.linspace(-0.5, -1.0, num=10):
            servo_large.value = pos
            time.sleep(0.02)
    else:
        counts["clean_small"] += 1
        add_log("Action: SMALL CLEAN EGG - Gate opening")
        time.sleep(3.0)
        for pos in np.linspace(-1.0, -0.5, num=15):
            servo_small.value = pos
            time.sleep(0.02)
        time.sleep(2.0)
        for pos in np.linspace(-0.5, -1.0, num=15):
            servo_small.value = pos
            time.sleep(0.02)
    release_busy()
 
def handle_dirty():
    global counts
    counts["dirty"] += 1
    add_log("Detected: DIRTY EGG (Passing through)")
    release_busy()
 
# ================= CAMERA & DETECTION =================
interpreter = Interpreter(model_path=MODEL_PATH, num_threads=4)
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()
_, input_h, input_w, _ = input_details[0]['shape']
 
def gen_frames():
    global system_busy, last_detection_time
    gst = ("libcamerasrc ! video/x-raw,width=640,height=480,"
           "framerate=20/1 ! videoconvert ! appsink drop=true "
           "max-buffers=1")
    cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
 
    while True:
        success, frame = cap.read()
        if not success:
            break
 
        img_h, img_w = frame.shape[:2]
        rgb        = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized    = cv2.resize(rgb, (input_w, input_h))
        input_data = (np.expand_dims(resized, axis=0)
                      .astype(np.float32) / 255.0)
 
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        output = interpreter.get_tensor(
                     output_details[0]['index'])[0].T
 
        rects, confs, ids = [], [], []
        for pred in output:
            scores   = pred[4:]
            class_id = np.argmax(scores)
            if scores[class_id] > CONF_THRESHOLD:
                xc, yc, w, h = pred[0:4]
                pw = int(w * img_w)
                ph = int(h * img_h)
                px = int((xc * img_w) - (pw / 2))
                py = int((yc * img_h) - (ph / 2))
                rects.append([px, py, pw, ph])
                confs.append(float(scores[class_id]))
                ids.append(class_id)
 
        indices = cv2.dnn.NMSBoxes(
                      rects, confs, CONF_THRESHOLD, NMS_THRESHOLD)
 
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, w, h = rects[i]
                cls  = ids[i]
                area = w * h
 
                color = (0, 255, 0) if cls == 0 else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
 
                aspect_ratio = min(w, h) / max(w, h)
                is_square    = aspect_ratio >= (1.0 - SQUARE_TOLERANCE)
                shape_label  = "FULL" if is_square else "PARTIAL"
                label = (f"{CLASS_NAMES[cls]} | "
                         f"{shape_label} | Area: {area}")
                cv2.putText(frame, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
 
                now = time.time()
                with busy_lock:
                    global tracking_data, tracking_class
                    already_busy     = system_busy
                    time_since_last  = now - last_detection_time
 
                    if not already_busy and \
                       time_since_last >= DETECTION_COOLDOWN:
                        if cls == 1:
                            if confs[i] >= DIRTY_CONF_THRESHOLD:
                                system_busy         = True
                                last_detection_time = now
                                threading.Thread(
                                    target=handle_dirty,
                                    daemon=True).start()
                        elif cls == 0 and is_square and area >= 40000:
                            system_busy         = True
                            last_detection_time = now
                            if area > AREA_THRESHOLD:
                                add_log(f"Decision: LARGE egg "
                                        f"(area={area})")
                                threading.Thread(
                                    target=handle_servo,
                                    args=("large",),
                                    daemon=True).start()
                            else:
                                add_log(f"Decision: SMALL egg "
                                        f"(area={area})")
                                threading.Thread(
                                    target=handle_servo,
                                    args=("small",),
                                    daemon=True).start()
 
        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n'
               + buffer.tobytes() + b'\r\n')
 
# ================= WEB ROUTES =================
@app.route('/')
def index():
    return render_template('index.html')
 
@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame')
 
@app.route('/toggle_conveyor', methods=['POST'])
def toggle_c():
    state = request.json.get('status')
    conveyor.on() if state == 'on' else conveyor.off()
    add_log(f"Conveyor turned {state.upper()}")
    return jsonify(success=True)
 
@app.route('/toggle_light', methods=['POST'])
def toggle_l():
    state = request.json.get('status')
    light.on() if state == 'on' else light.off()
    add_log(f"Light turned {state.upper()}")
    return jsonify(success=True)
 
@app.route('/reset_counts', methods=['POST'])
def reset():
    global counts
    counts = {"clean_small": 0, "clean_large": 0, "dirty": 0}
    add_log("Counters Reset to Zero")
    return jsonify(success=True)
 
@app.route('/get_data')
def get_data():
    return jsonify({"counts": counts, "logs": event_logs})
 
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, threaded=True)
