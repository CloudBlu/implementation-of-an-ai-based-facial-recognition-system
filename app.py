from flask import Flask, render_template, Response, jsonify, request
import cv2
import os
import json
import pandas as pd
from datetime import datetime
import logging
import threading
import time
from collections import deque
import numpy as np
import sys

import torch
if hasattr(torch.serialization, 'add_safe_globals'):
    from ultralytics.nn.tasks import DetectionModel
    torch.serialization.add_safe_globals([DetectionModel])

from logs.logging_utils import log_event
from ultralytics import YOLO
from insightface.app import FaceAnalysis
from insightface.utils.face_align import norm_crop
import onnxruntime as ort
import joblib

app = Flask(__name__)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============ CONFIGURATION ============
STREAM_URL = "http://192.168.0.151:8080/video"
ARC_MODEL_PATH = "models/arcface_w600k_r50.onnx"
BASELINE_CSV = "initial_assets/baseline_embeddings.csv"
KNN_PATH = "initial_assets/initial_knn_model.pkl"
LE_PATH = "initial_assets/label_encoder.pkl"
CENTROIDS_PATH = "initial_assets/centroids.pkl"
LOG_FILE = "logs/full_system_log.csv"
DRIFT_LOG = "monitoring_log.csv"

WINDOW = 20
PSI_THRESHOLD = 0.10
MIN_KNN_CONFIDENCE = 0.75
MIN_CENTROID_SIM = 0.35

# Global variables
camera = None
monitoring_thread = None
monitoring_active = False
latest_frame = None
current_stats = {
    'total_detections': 0,
    'total_faces': 0,
    'current_person': 'Unknown',
    'confidence': 0.0,
    'psi_status': 'OK',
    'last_detection_time': None
}

# ============ DRIFT ALERT SYSTEM ============
drift_alerts = []  
drift_alerts_lock = threading.Lock()

def add_drift_alert(person, psi_value):
    """Add a drift alert to the queue"""
    global drift_alerts
    with drift_alerts_lock:
        alert = {
            'id': f"{person}_{int(time.time())}",
            'person': person,
            'psi_value': psi_value,
            'timestamp': datetime.now().isoformat(),
            'status': 'pending'  # pending, approved, ignored
        }
        drift_alerts.append(alert)
        logger.info(f"[DRIFT ALERT] Added alert for {person}")
    return alert

# ============ HELPER FUNCTIONS ============
def expand_box(x1, y1, x2, y2, img_w, img_h, scale=0.60):
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2
    cy = y1 + h / 2
    new_w = w * (1 + scale)
    new_h = h * (1 + scale)
    nx1 = int(max(0, cx - new_w / 2))
    ny1 = int(max(0, cy - new_h / 2))
    nx2 = int(min(img_w, cx + new_w / 2))
    ny2 = int(min(img_h, cy + new_h / 2))
    return nx1, ny1, nx2, ny2

def psi(base, curr, buckets=10):
    base = np.array(base).ravel()
    curr = np.array(curr).ravel()
    edges = np.linspace(min(base.min(), curr.min()),
                        max(base.max(), curr.max()),
                        buckets + 1)
    b_hist, _ = np.histogram(base, bins=edges)
    c_hist, _ = np.histogram(curr, bins=edges)
    b_hist = b_hist / (len(base) + 1e-8)
    c_hist = c_hist / (len(curr) + 1e-8)
    psi_vals = (c_hist - b_hist) * np.log((c_hist + 1e-8) / (b_hist + 1e-8))
    return float(np.sum(psi_vals))

def cos_sim(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

# ============ MODELS INITIALIZATION ============
def init_models():
    global det, fa, arc, arc_input, knn, le, centroids, baseline_per_person, buffers
    
    logger.info("[INIT] Loading YOLOv8-face detector...")
    det = YOLO("models/yolov8s-face.pt")
    
    logger.info("[INIT] Loading InsightFace landmarks...")
    fa = FaceAnalysis(name="buffalo_l")
    fa.prepare(ctx_id=0, det_size=(512, 512))
    
    logger.info("[INIT] Loading ArcFace ONNX...")
    arc = ort.InferenceSession(
        ARC_MODEL_PATH,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    arc_input = arc.get_inputs()[0].name
    
    logger.info("[INIT] Loading baselines, model & centroids...")
    df = pd.read_csv(BASELINE_CSV)
    knn = joblib.load(KNN_PATH)
    le = joblib.load(LE_PATH)
    centroids = joblib.load(CENTROIDS_PATH)
    
    baseline_per_person = {
        person: df[df["label"] == person].iloc[:, :-1].values
        for person in df["label"].unique()
    }
    
    buffers = {p: deque(maxlen=WINDOW) for p in baseline_per_person.keys()}
    
    logger.info("[INIT] Models loaded successfully!")

def get_embedding(frame):
    """Extract ArcFace embedding from biggest face."""
    global det, fa, arc, arc_input
    
    results = det(frame, verbose=False)
    if len(results[0].boxes) == 0:
        return None, None, None

    boxes = results[0].boxes.xyxy.cpu().numpy()
    x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])).astype(int)

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = expand_box(x1, y1, x2, y2, w, h)

    face_crop = frame[y1:y2, x1:x2]
    faces = fa.get(face_crop)
    if len(faces) == 0:
        return None, None, None

    kps = faces[0].kps + np.array([x1, y1])
    aligned = norm_crop(frame, kps)

    resized = cv2.resize(aligned, (112, 112))
    blob = resized[:, :, ::-1].astype(np.float32)
    blob = (blob - 127.5) / 128.0
    blob = np.transpose(blob, (2, 0, 1))[None]

    emb = arc.run(None, {arc_input: blob})[0][0]
    return emb, aligned, (x1, y1, x2, y2)

# ============ MONITORING THREAD ============
def monitoring_worker():
    global monitoring_active, latest_frame, current_stats, camera
    global knn, le, centroids, baseline_per_person, buffers
    
    logger.info(f"[CAM] Opening stream: {STREAM_URL}")
    camera = cv2.VideoCapture(STREAM_URL)
    
    if not camera.isOpened():
        logger.error("Cannot open camera stream.")
        return
    
    logger.info("[RUN] Real-time drift monitoring started...")
    
    while monitoring_active:
        ret, frame = camera.read()
        if not ret:
            time.sleep(0.1)
            continue
        
        # Store frame for video feed
        latest_frame = frame.copy()
        
        emb, aligned, bbox = get_embedding(frame)
        if emb is None:
            continue
        
        # Update stats
        current_stats['total_detections'] += 1
        current_stats['total_faces'] += 1
        
        # KNN Recognition
        pred_enc = knn.predict([emb])[0]
        probs = knn.predict_proba([emb])[0]
        cls_idx = int(np.where(knn.classes_ == pred_enc)[0][0])
        
        confidence = float(probs[cls_idx])
        person = le.inverse_transform([pred_enc])[0]
        
        # Centroid consistency
        if person not in centroids:
            continue
        
        sim = cos_sim(emb, centroids[person])
        
        if confidence < MIN_KNN_CONFIDENCE or sim < MIN_CENTROID_SIM:
            logger.warning(f"[REJECT] '{person}' conf={confidence:.3f}, sim={sim:.3f}")

            log_event(
                phase="phase2",
                event="REJECTED_SAMPLE",
                subject="Unknown",
                accuracy=confidence,
                extra_info=f"conf={confidence:.3f}, sim={sim:.3f}"
            )
            continue
        
        # Update current stats
        current_stats['current_person'] = person
        current_stats['confidence'] = confidence
        current_stats['last_detection_time'] = datetime.now().isoformat()
        
        # Draw detection on frame
        if bbox:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(latest_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            text = f"{person} ({confidence:.2f})"
            cv2.putText(latest_frame, text, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        # PSI Drift Detection
        buffers[person].append(emb)
        
        if len(buffers[person]) >= WINDOW:
            base = baseline_per_person[person]
            curr = np.array(buffers[person])
            p = psi(base, curr)
            
            status = "DRIFT" if p > PSI_THRESHOLD else "OK"
            current_stats['psi_status'] = status
            current_stats['psi_value'] = p
            
            logger.info(f"[PSI] {person}: psi={p:.3f} → {status}")

            log_event(
                phase="phase2",
                event="PSI_OK" if status == "OK" else "DRIFT_DETECTED",
                subject=person,
                psi=p,
                accuracy=confidence,
                extra_info=f"conf={confidence:.3f}, sim={sim:.3f}"
            )
            
            # Save to drift log
            ts = datetime.now().isoformat()
            row = pd.DataFrame([[ts, person, p, status]],
                             columns=["timestamp", "person", "psi", "status"])
            row.to_csv(DRIFT_LOG, mode="a", header=False, index=False)
            if status == "DRIFT":
                add_drift_alert(person, p)

        time.sleep(0.03)  
    
    if camera:
        camera.release()
    logger.info("[EXIT] Monitoring stopped.")

def start_monitoring():
    global monitoring_thread, monitoring_active
    
    if monitoring_thread and monitoring_thread.is_alive():
        logger.warning("Monitoring already running!")
        return
    
    monitoring_active = True
    monitoring_thread = threading.Thread(target=monitoring_worker, daemon=True)
    monitoring_thread.start()
    logger.info("Monitoring thread started.")

def stop_monitoring():
    global monitoring_active
    monitoring_active = False
    logger.info("Stopping monitoring...")

# ============ FLASK ROUTES ============
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/monitor')
def monitor():
    return render_template('monitor.html')

@app.route('/logs')
def logs():
    return render_template('logs.html')

@app.route('/register')
def register():
    return render_template('register.html')

@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            if latest_frame is not None:
                ret, buffer = cv2.imencode('.jpg', latest_frame)
                if ret:
                    frame = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.03)
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/logs')
def get_logs():
    try:
        logger.info(f"[DEBUG] Attempting to read logs from: {LOG_FILE}")
        logger.info(f"[DEBUG] File exists: {os.path.exists(LOG_FILE)}")
        
        if os.path.exists(LOG_FILE):
            df = pd.read_csv(LOG_FILE)
            logger.info(f"[DEBUG] Loaded {len(df)} log entries")
            logger.info(f"[DEBUG] Columns: {df.columns.tolist()}")
            
            # Replace NaN with None (converts to null in JSON)
            df = df.fillna('')
            
            # Convert to list of dictionaries
            recent_logs = df.tail(100).to_dict('records')
            
            # Ensure all fields are present and clean
            for log in recent_logs:
                if 'timestamp' not in log or not log['timestamp']:
                    log['timestamp'] = ''
                if 'phase' not in log or not log['phase']:
                    log['phase'] = ''
                if 'event' not in log or not log['event']:
                    log['event'] = ''
                if 'subject' not in log or not log['subject']:
                    log['subject'] = ''
                if 'extra_info' not in log or not log['extra_info']:
                    log['extra_info'] = ''
                if 'psi' not in log or log['psi'] == '':
                    log['psi'] = ''
                if 'accuracy' not in log or log['accuracy'] == '':
                    log['accuracy'] = ''
            
            logger.info(f"[DEBUG] Returning {len(recent_logs)} logs")
            return jsonify({'success': True, 'logs': recent_logs})
        else:
            logger.error(f"[DEBUG] Log file not found at: {LOG_FILE}")
            return jsonify({'success': False, 'message': f'Log file not found: {LOG_FILE}'})
    except Exception as e:
        logger.error(f"[ERROR] Error reading logs: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/drift_logs')
def get_drift_logs():
    try:
        if os.path.exists(DRIFT_LOG):
            df = pd.read_csv(DRIFT_LOG)
            df = df.fillna('')
            recent_logs = df.tail(50).to_dict('records')
            return jsonify({'success': True, 'logs': recent_logs})
        else:
            return jsonify({'success': True, 'logs': []})
    except Exception as e:
        logger.error(f"Error reading drift logs: {str(e)}")
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/debug/files')
def debug_files():
    """Debug endpoint to check file paths and existence"""
    import glob
    
    info = {
        'log_file_path': LOG_FILE,
        'log_file_absolute_path': os.path.abspath(LOG_FILE),
        'log_file_exists': os.path.exists(LOG_FILE),
        'drift_log_path': DRIFT_LOG,
        'drift_log_exists': os.path.exists(DRIFT_LOG),
        'current_directory': os.getcwd(),
        'logs_directory_exists': os.path.exists('logs'),
        'csv_files_in_logs': glob.glob('logs/*.csv') if os.path.exists('logs') else []
    }
    
    if os.path.exists(LOG_FILE):
        try:
            df = pd.read_csv(LOG_FILE)
            info['log_rows'] = len(df)
            info['log_columns'] = df.columns.tolist()
            info['sample_row'] = df.head(1).to_dict('records')[0] if len(df) > 0 else None
        except Exception as e:
            info['log_error'] = str(e)
            import traceback
            info['log_traceback'] = traceback.format_exc()
    
    return jsonify(info)

@app.route('/api/test_logs')
def test_logs():
    """Simple test endpoint to verify logs can be read"""
    try:
        df = pd.read_csv(LOG_FILE)
        return jsonify({
            'success': True,
            'message': f'Successfully read {len(df)} rows',
            'columns': df.columns.tolist(),
            'first_row': df.head(1).to_dict('records')[0] if len(df) > 0 else None
        })
    except Exception as e:
        import traceback
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        })

@app.route('/api/stats')
def get_stats():
    return jsonify({
        'success': True,
        'stats': current_stats
    })

@app.route('/api/status')
def system_status():
    return jsonify({
        'success': True,
        'monitoring_active': monitoring_active,
        'camera_connected': camera is not None and camera.isOpened() if camera else False,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/control/start', methods=['POST'])
def start_monitoring_api():
    try:
        start_monitoring()
        return jsonify({'success': True, 'message': 'Monitoring started'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/control/stop', methods=['POST'])
def stop_monitoring_api():
    try:
        stop_monitoring()
        return jsonify({'success': True, 'message': 'Monitoring stopped'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/register', methods=['POST'])
def register_person_api():
    """API endpoint to register a new person using standalone registration.py"""
    import subprocess
    import tempfile
    import shutil
    from werkzeug.utils import secure_filename
    
    try:
        # Get form data
        name = request.form.get('name')
        if not name:
            return jsonify({'success': False, 'message': 'Name is required'})
        
        # Sanitize name for directory
        safe_name = secure_filename(name)
        
        # Get uploaded photos
        photos = request.files.getlist('photos')
        if len(photos) < 3:
            return jsonify({'success': False, 'message': 'At least 3 photos required'})
        
        # Create temporary directory for this person's photos
        registration_dir = "registration_photos"
        os.makedirs(registration_dir, exist_ok=True)
        
        person_dir = os.path.join(registration_dir, safe_name)
        os.makedirs(person_dir, exist_ok=True)
        
        # Save uploaded photos
        saved_count = 0
        for i, photo in enumerate(photos):
            if photo and photo.filename:
                filename = secure_filename(f"{safe_name}_{i}_{photo.filename}")
                filepath = os.path.join(person_dir, filename)
                photo.save(filepath)
                saved_count += 1
        
        logger.info(f"[REGISTER] Saved {saved_count} photos for {name} in {person_dir}")
        
        # Call registration.py script
        logger.info(f"[REGISTER] Running registration script for {name}...")
        
        result = subprocess.run(
            [sys.executable, "registration.py", "--name", name, "--photo-dir", person_dir],
            capture_output=True,
            text=True,
            timeout=1000  
        )
        
        # Check if registration was successful
        if result.returncode == 0:
            logger.info(f"[REGISTER] Successfully registered {name}")
            
            # Reload models in the monitoring thread
            reload_models()
            
            # Cleanup photos directory
            try:
                shutil.rmtree(person_dir)
            except:
                pass
            
            return jsonify({
                'success': True,
                'message': f'Successfully registered {name}',
                'details': result.stdout
            })
        else:
            logger.error(f"[REGISTER] Registration failed: {result.stderr}")
            return jsonify({
                'success': False,
                'message': 'Registration failed',
                'error': result.stderr
            })
    
    except subprocess.TimeoutExpired:
        return jsonify({
            'success': False,
            'message': 'Registration timeout - processing took too long'
        })
    except Exception as e:
        logger.error(f"[REGISTER ERROR] {str(e)}")
        return jsonify({'success': False, 'message': str(e)})


def reload_models():
    """Reload models after registration"""
    global knn, le, centroids, baseline_per_person, buffers
    
    try:
        logger.info("[RELOAD] Reloading models after registration...")
        
        df = pd.read_csv(BASELINE_CSV)
        knn = joblib.load(KNN_PATH)
        le = joblib.load(LE_PATH)
        centroids = joblib.load(CENTROIDS_PATH)
        
        baseline_per_person = {
            person: df[df["label"] == person].iloc[:, :-1].values
            for person in df["label"].unique()
        }
        
        # Add buffers for any new people
        for person in baseline_per_person.keys():
            if person not in buffers:
                buffers[person] = deque(maxlen=WINDOW)
        
        logger.info("[RELOAD] Models reloaded successfully!")
        
    except Exception as e:
        logger.error(f"[RELOAD ERROR] {str(e)}")

@app.route('/api/drift_alerts')
def get_drift_alerts():
    """Get pending drift alerts"""
    global drift_alerts
    with drift_alerts_lock:
        pending = [a for a in drift_alerts if a['status'] == 'pending']
        return jsonify({'success': True, 'alerts': pending})

@app.route('/api/drift_alerts/<alert_id>/approve', methods=['POST'])
def approve_drift_alert(alert_id):
    """User approved retraining"""
    global drift_alerts
    
    with drift_alerts_lock:
        alert = next((a for a in drift_alerts if a['id'] == alert_id), None)
        if not alert:
            return jsonify({'success': False, 'message': 'Alert not found'})
        
        alert['status'] = 'approved'
        person = alert['person']
        psi_value = alert['psi_value']
    
    # Log the approval
    log_event(
        phase="phase3",
        event="RETRAIN_APPROVED_BY_USER",
        subject=person,
        psi=psi_value,
        extra_info="User approved retraining via notification"
    )
    
    # Trigger retraining
    try:
        logger.info(f"[RETRAIN] Starting approved retrain for {person}")
        
        import subprocess
        result = subprocess.run(
            [sys.executable, "phase3_retrain_person.py", "--person", person],
            capture_output=True,
            text=True,
            timeout=120
        )
        
        if result.returncode == 0:
            # Reload models
            reload_models()
            
            log_event(
                phase="phase3",
                event="RETRAIN_COMPLETED",
                subject=person,
                extra_info="Retraining completed after user approval"
            )
            
            return jsonify({
                'success': True,
                'message': f'Successfully retrained {person}'
            })
        else:
            log_event(
                phase="phase3",
                event="RETRAIN_FAILED",
                subject=person,
                extra_info=f"Retraining failed: {result.stderr}"
            )
            
            return jsonify({
                'success': False,
                'message': 'Retraining failed',
                'error': result.stderr
            })
    
    except Exception as e:
        logger.error(f"[RETRAIN ERROR] {str(e)}")
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/drift_alerts/<alert_id>/ignore', methods=['POST'])
def ignore_drift_alert(alert_id):
    """User ignored drift alert"""
    global drift_alerts
    
    with drift_alerts_lock:
        alert = next((a for a in drift_alerts if a['id'] == alert_id), None)
        if not alert:
            return jsonify({'success': False, 'message': 'Alert not found'})
        
        alert['status'] = 'ignored'
        person = alert['person']
        psi_value = alert['psi_value']
    
    # Log the ignore action
    log_event(
        phase="phase2",
        event="RETRAIN_IGNORED_BY_USER",
        subject=person,
        psi=psi_value,
        extra_info="User ignored drift alert"
    )
    
    logger.info(f"[DRIFT ALERT] User ignored alert for {person}")
    
    return jsonify({'success': True, 'message': f'Ignored drift alert for {person}'})

# ============ MAIN ============
if __name__ == '__main__':
    # Initialize models on startup
    init_models()
    
    # Start monitoring automatically
    start_monitoring()
    
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)