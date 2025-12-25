from flask import Flask, request, jsonify, render_template_string
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os
import base64
import re
import requests

app = Flask(__name__)

# -----------------------------
# HTML Template for Test UI
# -----------------------------
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Eye Photorefraction API</title>
    <style>
        * { box-sizing: border-box; }
        body { font-family: Arial, sans-serif; max-width: 800px; margin: 50px auto; padding: 20px; background: #f9f9f9; }
        h1 { color: #333; text-align: center; }
        h3 { color: #555; margin-top: 25px; }
        .container { background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        input, button, textarea { margin: 10px 0; padding: 12px; width: 100%; border: 1px solid #ddd; border-radius: 5px; }
        button { background: #4CAF50; color: white; border: none; cursor: pointer; font-size: 16px; }
        button:hover { background: #45a049; }
        .tab-buttons { display: flex; gap: 5px; margin-bottom: 15px; }
        .tab-buttons button { flex: 1; background: #e0e0e0; color: #333; }
        .tab-buttons button.active { background: #4CAF50; color: white; }
        .tab-content { display: none; }
        .tab-content.active { display: block; }
        #result { margin-top: 20px; padding: 15px; border-radius: 5px; }
        .success { background: #d4edda; border: 1px solid #c3e6cb; }
        .error { background: #f8d7da; border: 1px solid #f5c6cb; }
        textarea { height: 80px; font-family: monospace; resize: vertical; }
        .optional-section { background: #f5f5f5; padding: 15px; border-radius: 5px; margin-top: 20px; }
        pre { background: #f0f0f0; padding: 10px; border-radius: 5px; overflow-x: auto; }
        .api-info { background: #e3f2fd; padding: 15px; border-radius: 5px; margin-top: 20px; }
        .api-info code { background: #fff; padding: 2px 6px; border-radius: 3px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>👁️ Eye Photorefraction API</h1>
        <p style="text-align: center;">Analyze eye images for refractive errors (Myopia/Hypermetropia)</p>
        
        <div class="api-info">
            <strong>API Endpoint:</strong> <code>POST /analyze</code><br>
            <strong>Image Sources:</strong> <code>image</code> (file), <code>image_base64</code>, <code>image_url</code>, <code>image_path</code><br>
            <strong>Optional:</strong> <code>data</code> (JSON object with custom data)
        </div>

        <h3>Choose Image Source:</h3>
        <div class="tab-buttons">
            <button class="active" onclick="switchTab('file')">📁 File Upload</button>
            <button onclick="switchTab('base64')">📝 Base64</button>
            <button onclick="switchTab('url')">🌐 URL</button>
            <button onclick="switchTab('path')">📂 Path</button>
        </div>

        <div id="tab-file" class="tab-content active">
            <input type="file" id="imageInput" accept="image/*">
        </div>

        <div id="tab-base64" class="tab-content">
            <textarea id="base64Input" placeholder="Paste base64 encoded image here (with or without data:image/... prefix)"></textarea>
        </div>

        <div id="tab-url" class="tab-content">
            <input type="text" id="urlInput" placeholder="Enter image URL (e.g., https://example.com/eye.jpg)">
        </div>

        <div id="tab-path" class="tab-content">
            <input type="text" id="pathInput" placeholder="Enter server file path (e.g., C:\\images\\eye.jpg)">
        </div>

        <div class="optional-section">
            <h3 style="margin-top: 0;">Optional Data (JSON)</h3>
            <textarea id="optionalData" placeholder='{"patient_id": "123", "name": "John Doe", "age": 25}'></textarea>
        </div>

        <button onclick="analyzeImage()">🔍 Analyze Image</button>
        
        <div id="result"></div>
    </div>

    <script>
        let activeTab = 'file';

        function switchTab(tab) {
            activeTab = tab;
            document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
            document.querySelectorAll('.tab-buttons button').forEach(el => el.classList.remove('active'));
            document.getElementById('tab-' + tab).classList.add('active');
            event.target.classList.add('active');
        }

        async function analyzeImage() {
            const resultDiv = document.getElementById('result');
            resultDiv.innerHTML = '<p>⏳ Analyzing...</p>';

            let requestBody;
            let headers = {};

            let optionalData = null;
            const optionalDataStr = document.getElementById('optionalData').value.trim();
            if (optionalDataStr) {
                try {
                    optionalData = JSON.parse(optionalDataStr);
                } catch (e) {
                    resultDiv.innerHTML = '<div class="error"><p>❌ Invalid JSON in optional data field</p></div>';
                    return;
                }
            }

            try {
                if (activeTab === 'file') {
                    const input = document.getElementById('imageInput');
                    if (!input.files[0]) {
                        resultDiv.innerHTML = '<div class="error"><p>Please select an image first!</p></div>';
                        return;
                    }
                    requestBody = new FormData();
                    requestBody.append('image', input.files[0]);
                    if (optionalData) {
                        requestBody.append('data', JSON.stringify(optionalData));
                    }
                } else if (activeTab === 'base64') {
                    const base64 = document.getElementById('base64Input').value.trim();
                    if (!base64) {
                        resultDiv.innerHTML = '<div class="error"><p>Please enter base64 image data!</p></div>';
                        return;
                    }
                    requestBody = JSON.stringify({ image_base64: base64, data: optionalData });
                    headers['Content-Type'] = 'application/json';
                } else if (activeTab === 'url') {
                    const url = document.getElementById('urlInput').value.trim();
                    if (!url) {
                        resultDiv.innerHTML = '<div class="error"><p>Please enter an image URL!</p></div>';
                        return;
                    }
                    requestBody = JSON.stringify({ image_url: url, data: optionalData });
                    headers['Content-Type'] = 'application/json';
                } else if (activeTab === 'path') {
                    const path = document.getElementById('pathInput').value.trim();
                    if (!path) {
                        resultDiv.innerHTML = '<div class="error"><p>Please enter a file path!</p></div>';
                        return;
                    }
                    requestBody = JSON.stringify({ image_path: path, data: optionalData });
                    headers['Content-Type'] = 'application/json';
                }

                const response = await fetch('/analyze', {
                    method: 'POST',
                    headers: headers,
                    body: requestBody
                });

                const data = await response.json();

                if (response.ok) {
                    let userDataHtml = '';
                    if (data.user_data) {
                        userDataHtml = `<p><strong>User Data:</strong></p><pre>${JSON.stringify(data.user_data, null, 2)}</pre>`;
                    }
                    
                    // Build eye details HTML
                    let eyeDetailsHtml = '';
                    if (data.details && data.details.length > 0) {
                        eyeDetailsHtml = '<div style="margin-top: 15px; padding-top: 15px; border-top: 1px solid #c3e6cb;">';
                        eyeDetailsHtml += '<strong>Eye Analysis Details:</strong>';
                        data.details.forEach((eye, idx) => {
                            eyeDetailsHtml += `
                                <div style="background: #fff; padding: 10px; margin: 10px 0; border-radius: 5px;">
                                    <strong>Eye ${idx + 1} (${eye.eye}):</strong><br>
                                    • Diagnosis: <strong>${eye.diagnosis}</strong> (${eye.confidence} confidence)<br>
                                    • Crescent Detected: ${eye.crescent_detected ? 'Yes' : 'No'}<br>
                                    ${eye.crescent_position ? '• Crescent Position: [' + eye.crescent_position.join(', ') + ']<br>' : ''}
                                    ${eye.pupil_center ? '• Pupil Center: [' + eye.pupil_center.join(', ') + ']<br>' : ''}
                                    ${eye.offset_ratio !== undefined ? '• Offset Ratio: ' + eye.offset_ratio + '<br>' : ''}
                                </div>
                            `;
                        });
                        eyeDetailsHtml += '</div>';
                    }
                    
                    resultDiv.innerHTML = `
                        <div class="success">
                            <h3>✅ Result: ${data.result}</h3>
                            <p><strong>Confidence:</strong> ${data.confidence}</p>
                            <p><strong>Face Detected:</strong> ${data.face_detected ? 'Yes' : 'No'}</p>
                            <p><strong>Eyes Analyzed:</strong> ${data.eyes_analyzed}</p>
                            ${eyeDetailsHtml}
                            ${userDataHtml}
                            <p style="margin-top: 15px;"><em>📋 ${data.note}</em></p>
                        </div>
                    `;
                } else {
                    resultDiv.innerHTML = `<div class="error"><p>❌ Error: ${data.error}</p></div>`;
                }
            } catch (error) {
                resultDiv.innerHTML = `<div class="error"><p>❌ Error: ${error.message}</p></div>`;
            }
        }
    </script>
</body>
</html>
'''

# -----------------------------
# Main Route - Test UI
# -----------------------------
@app.route("/")
def home():
    return render_template_string(HTML_TEMPLATE)

# -----------------------------
# MediaPipe FaceMesh (New API)
# -----------------------------
# Download the model if not present
MODEL_PATH = "face_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print("Downloading face landmarker model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model downloaded.")

# Create FaceLandmarker
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    num_faces=1
)
face_landmarker = vision.FaceLandmarker.create_from_options(options)

# -----------------------------
# Extract Eye Region
# -----------------------------
def extract_eye(frame, landmarks, w, h, eye="left"):
    """Extract eye region from face using landmarks"""
    if eye == "left":
        # Left eye landmarks
        eye_points = [33, 133, 160, 159, 158, 157, 173, 153, 154, 155, 144, 145, 246]
    else:
        # Right eye landmarks
        eye_points = [362, 263, 387, 386, 385, 384, 398, 382, 381, 380, 373, 374, 466]
    
    xs = [int(landmarks[p].x * w) for p in eye_points]
    ys = [int(landmarks[p].y * h) for p in eye_points]

    padding = 15
    x1, x2 = max(min(xs) - padding, 0), min(max(xs) + padding, w)
    y1, y2 = max(min(ys) - padding, 0), min(max(ys) + padding, h)

    return frame[y1:y2, x1:x2]

# -----------------------------
# Detect Pupil Center
# -----------------------------
def detect_pupil_center(eye_img):
    """Detect pupil center using multiple methods for robustness"""
    gray = cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY) if len(eye_img.shape) == 3 else eye_img
    h, w = gray.shape[:2]
    
    # Method 1: Dark region detection (pupil is dark)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, dark_thresh = cv2.threshold(blurred, 50, 255, cv2.THRESH_BINARY_INV)
    
    contours, _ = cv2.findContours(dark_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Find most circular contour (likely pupil)
        best_contour = None
        best_circularity = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            perimeter = cv2.arcLength(cnt, True)
            if perimeter > 0 and area > 50:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                if circularity > best_circularity:
                    best_circularity = circularity
                    best_contour = cnt
        
        if best_contour is not None:
            M = cv2.moments(best_contour)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                return cx, cy
    
    # Fallback: Use image center
    return w // 2, h // 2

# -----------------------------
# Crescent Detection (Enhanced)
# -----------------------------
def detect_crescent(eye_img):
    """Detect IR reflection crescent with adaptive thresholding"""
    if eye_img is None or eye_img.size == 0:
        return None, None
    
    # Handle both color and grayscale
    if len(eye_img.shape) == 3:
        gray = cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = eye_img.copy()
    
    h, w = gray.shape[:2]
    
    # Enhance contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Try multiple threshold levels for robustness
    best_contour = None
    best_area = 0
    
    for thresh_val in [180, 200, 220, 240]:
        _, thresh = cv2.threshold(enhanced, thresh_val, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            # Filter by reasonable size (not too small, not too large)
            if 10 < area < (h * w * 0.3) and area > best_area:
                best_area = area
                best_contour = cnt
    
    if best_contour is None:
        return None, None
    
    # Get crescent centroid
    M = cv2.moments(best_contour)
    if M["m00"] == 0:
        return None, None
    
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    
    # Get bounding box for shape analysis
    x, y, bw, bh = cv2.boundingRect(best_contour)
    
    return (cx, cy), {"area": best_area, "width": bw, "height": bh}

# -----------------------------
# Analyze Single Eye
# -----------------------------
def analyze_single_eye(eye_img):
    """Analyze a single eye image for refractive error"""
    if eye_img is None or eye_img.size == 0:
        return None
    
    h, w = eye_img.shape[:2]
    
    # Detect pupil center
    pupil_cx, pupil_cy = detect_pupil_center(eye_img)
    
    # Detect crescent (IR reflection)
    crescent_center, crescent_info = detect_crescent(eye_img)
    
    if crescent_center is None:
        return {
            "diagnosis": "Normal",
            "confidence": "low",
            "crescent_detected": False,
            "crescent_position": None,
            "pupil_center": (pupil_cx, pupil_cy)
        }
    
    crescent_x, crescent_y = crescent_center
    
    # Calculate relative position
    # Crescent offset from pupil center
    offset_x = crescent_x - pupil_cx
    offset_ratio = offset_x / (w / 2) if w > 0 else 0
    
    # Classification based on crescent position relative to pupil
    # In photorefraction:
    # - Crescent on OPPOSITE side of light source = Myopia (nearsighted)
    # - Crescent on SAME side as light source = Hypermetropia (farsighted)
    # - Centered/symmetric = Normal (emmetropia)
    
    # Determine confidence based on offset magnitude
    abs_ratio = abs(offset_ratio)
    if abs_ratio < 0.15:
        diagnosis = "Normal"
        confidence = "high" if abs_ratio < 0.08 else "medium"
    elif offset_x < 0:
        diagnosis = "Myopia"
        confidence = "high" if abs_ratio > 0.3 else "medium"
    else:
        diagnosis = "Hypermetropia"
        confidence = "high" if abs_ratio > 0.3 else "medium"
    
    return {
        "diagnosis": diagnosis,
        "confidence": confidence,
        "crescent_detected": True,
        "crescent_position": crescent_center,
        "crescent_info": crescent_info,
        "pupil_center": (pupil_cx, pupil_cy),
        "offset_ratio": round(offset_ratio, 3)
    }

# -----------------------------
# Check if image is likely an eye region
# -----------------------------
def is_eye_region(frame):
    """Heuristically determine if image is a cropped eye region"""
    h, w = frame.shape[:2]
    aspect_ratio = w / h if h > 0 else 0
    
    # Eye regions typically have wider aspect ratio
    # and relatively small dimensions compared to full face
    if 0.5 < aspect_ratio < 4.0 and max(h, w) < 800:
        # Check for typical eye features (bright reflection, dark pupil)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        
        # Look for both very dark and very bright regions
        dark_pixels = np.sum(gray < 50)
        bright_pixels = np.sum(gray > 200)
        total_pixels = gray.size
        
        has_dark = dark_pixels > total_pixels * 0.01
        has_bright = bright_pixels > total_pixels * 0.001
        
        return has_dark or has_bright
    
    return False

# -----------------------------
# Helper: Load image from various sources
# -----------------------------
def load_image_from_source(request_obj):
    """
    Load image from multiple sources:
    - File upload (multipart/form-data)
    - Base64 encoded string (JSON body: {"image_base64": "..."})
    - Image URL (JSON body: {"image_url": "..."})
    - File path on server (JSON body: {"image_path": "..."})
    
    Returns: (frame, error_message)
    """
    frame = None
    
    # Option 1: File upload
    if "image" in request_obj.files:
        file = request_obj.files["image"]
        npimg = np.frombuffer(file.read(), np.uint8)
        frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
        if frame is not None:
            return frame, None
    
    # Try to get JSON data
    json_data = None
    if request_obj.is_json:
        json_data = request_obj.get_json()
    elif request_obj.form:
        # Handle form data with JSON fields
        json_data = {}
        for key in ["image_base64", "image_url", "image_path", "data"]:
            if key in request_obj.form:
                json_data[key] = request_obj.form[key]
    
    if json_data:
        # Option 2: Base64 encoded image
        if "image_base64" in json_data and json_data["image_base64"]:
            try:
                base64_str = json_data["image_base64"]
                # Remove data URL prefix if present (e.g., "data:image/jpeg;base64,")
                if "," in base64_str:
                    base64_str = base64_str.split(",")[1]
                # Remove any whitespace
                base64_str = re.sub(r'\s+', '', base64_str)
                img_data = base64.b64decode(base64_str)
                npimg = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
                if frame is not None:
                    return frame, None
            except Exception as e:
                return None, f"Invalid base64 image: {str(e)}"
        
        # Option 3: Image URL
        if "image_url" in json_data and json_data["image_url"]:
            try:
                url = json_data["image_url"]
                response = requests.get(url, timeout=10)
                response.raise_for_status()
                npimg = np.frombuffer(response.content, np.uint8)
                frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
                if frame is not None:
                    return frame, None
                return None, "Could not decode image from URL"
            except requests.exceptions.RequestException as e:
                return None, f"Failed to fetch image from URL: {str(e)}"
        
        # Option 4: File path on server
        if "image_path" in json_data and json_data["image_path"]:
            try:
                path = json_data["image_path"]
                if not os.path.exists(path):
                    return None, f"File not found: {path}"
                frame = cv2.imread(path)
                if frame is not None:
                    return frame, None
                return None, "Could not read image from path"
            except Exception as e:
                return None, f"Error reading file: {str(e)}"
    
    return None, "No image provided. Use 'image' (file), 'image_base64', 'image_url', or 'image_path'"

# -----------------------------
# Helper: Get optional user data
# -----------------------------
def get_user_data(request_obj):
    """
    Extract optional user data from request.
    Can be sent as JSON field 'data' or form field 'data'
    """
    user_data = {}
    
    if request_obj.is_json:
        json_data = request_obj.get_json()
        if "data" in json_data:
            user_data = json_data["data"]
    elif "data" in request_obj.form:
        try:
            import json
            user_data = json.loads(request_obj.form["data"])
        except:
            user_data = {"raw": request_obj.form["data"]}
    
    return user_data

# -----------------------------
# Flask API
# -----------------------------
@app.route("/analyze", methods=["POST"])
def analyze():
    # Load image from various sources
    frame, error = load_image_from_source(request)
    
    if frame is None:
        return jsonify({"error": error}), 400
    
    # Get optional user data
    user_data = get_user_data(request)

    h, w = frame.shape[:2]
    
    # Ensure image is in color format
    if len(frame.shape) == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    eyes_analyzed = []
    face_detected = False
    
    # Try face detection first
    try:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = face_landmarker.detect(mp_image)
        
        if result.face_landmarks:
            face_detected = True
            landmarks = result.face_landmarks[0]
            
            # Analyze both eyes
            for eye_name in ["left", "right"]:
                eye_img = extract_eye(frame, landmarks, w, h, eye=eye_name)
                if eye_img is not None and eye_img.size > 0:
                    analysis = analyze_single_eye(eye_img)
                    if analysis:
                        analysis["eye"] = eye_name
                        eyes_analyzed.append(analysis)
    except Exception as e:
        pass  # Fall through to direct analysis
    
    # If no face detected, analyze image directly as eye region
    if not face_detected:
        # Check if image looks like an eye region or multiple eyes
        if is_eye_region(frame):
            # Check if image contains multiple eyes (wide aspect ratio)
            aspect_ratio = w / h if h > 0 else 1
            
            if aspect_ratio > 1.8:
                # Likely contains both eyes - split horizontally
                mid = w // 2
                left_eye = frame[:, :mid]
                right_eye = frame[:, mid:]
                
                for eye_img, eye_name in [(left_eye, "right"), (right_eye, "left")]:
                    analysis = analyze_single_eye(eye_img)
                    if analysis:
                        analysis["eye"] = eye_name
                        eyes_analyzed.append(analysis)
            else:
                # Single eye
                analysis = analyze_single_eye(frame)
                if analysis:
                    analysis["eye"] = "unknown"
                    eyes_analyzed.append(analysis)
        else:
            # Try analyzing whole image anyway
            analysis = analyze_single_eye(frame)
            if analysis:
                analysis["eye"] = "unknown"
                eyes_analyzed.append(analysis)
    
    if not eyes_analyzed:
        return jsonify({"error": "Could not analyze eye region. Please ensure the image contains visible eyes with light reflection."}), 400
    
    # Determine overall result
    diagnoses = [e["diagnosis"] for e in eyes_analyzed]
    confidences = [e["confidence"] for e in eyes_analyzed]
    
    # Priority: Myopia/Hypermetropia with high confidence > medium > Normal
    def priority(d, c):
        score = 0
        if d != "Normal":
            score += 10
        if c == "high":
            score += 5
        elif c == "medium":
            score += 2
        return score
    
    best_idx = max(range(len(eyes_analyzed)), key=lambda i: priority(diagnoses[i], confidences[i]))
    primary_result = diagnoses[best_idx]
    primary_confidence = confidences[best_idx]
    
    response = {
        "result": primary_result,
        "confidence": primary_confidence,
        "face_detected": face_detected,
        "eyes_analyzed": len(eyes_analyzed),
        "details": eyes_analyzed,
        "note": "Photorefraction-based screening only, not medical diagnosis. Consult an ophthalmologist for accurate assessment."
    }
    
    # Include user data in response if provided
    if user_data:
        response["user_data"] = user_data

    return jsonify(response)

# -----------------------------
# Run Server
# -----------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
