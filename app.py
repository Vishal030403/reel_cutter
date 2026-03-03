from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os
import subprocess
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
import threading
import json
from datetime import datetime

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend-backend communication

# Configuration
UPLOAD_FOLDER = Path('uploads')
OUTPUT_FOLDER = Path('output_clips')
RESULTS_FOLDER = Path('results')
ALLOWED_EXTENSIONS = {'mp4', 'mov', 'avi', 'webm'}
MAX_FILE_SIZE = 500 * 1024 * 1024  # 500MB

# Create necessary directories
UPLOAD_FOLDER.mkdir(exist_ok=True)
OUTPUT_FOLDER.mkdir(exist_ok=True)
RESULTS_FOLDER.mkdir(exist_ok=True)

# Global variable to track processing status
processing_status = {}

# Video processing configuration
CLIP_DURATION = 15
PADDING_X_FRAC = 0.30
PADDING_Y_FRAC = 0.45
VERTICAL_BIAS = 0.40
MIN_SAFETY_MARGIN = 50
ZOOM_OUT_FACTOR = 0.75

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_smart_crop_for_clip(video_path, start_time, duration, crop_width, crop_height, fps, video_width, video_height, model):
    """Track faces throughout the clip with advanced smoothing."""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000)
    
    frame_count = 0
    target_frame_count = int(duration * fps)
    face_positions = []
    crop_history = []
    
    while frame_count < target_frame_count:
        ret, frame = cap.read()
        if not ret:
            break
        
        results = model(frame, conf=0.25, verbose=False)
        
        people_in_frame = []
        for r in results:
            for box in r.boxes:
                if int(box.cls) == 0:  # Person
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    w = x2 - x1
                    h = y2 - y1
                    area = w * h
                    
                    if w > 30 and h > 50 and area > 1500:
                        people_in_frame.append({
                            'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                            'cx': (x1 + x2) / 2, 'cy': (y1 + y2) / 2,
                            'w': w, 'h': h, 'area': area
                        })
        
        if people_in_frame:
            people_in_frame.sort(key=lambda x: x['area'], reverse=True)
            main_people = people_in_frame[:min(3, len(people_in_frame))]
            
            min_x = min(p['x1'] for p in main_people)
            max_x = max(p['x2'] for p in main_people)
            min_y = min(p['y1'] for p in main_people)
            max_y = max(p['y2'] for p in main_people)
            
            combined_cx = (min_x + max_x) / 2
            combined_cy = (min_y + max_y) / 2
            people_width = max_x - min_x
            people_height = max_y - min_y
            
            face_positions.append({
                'cx': combined_cx, 'cy': combined_cy,
                'w': people_width, 'h': people_height,
                'num_people': len(main_people),
                'top': min_y, 'bottom': max_y,
                'left': min_x, 'right': max_x
            })
        
        frame_count += 1
    
    cap.release()
    
    if not face_positions:
        return (video_width - crop_width) // 2, (video_height - crop_height) // 2
    
    # Calculate best crop position
    all_cx = [p['cx'] for p in face_positions]
    all_cy = [p['cy'] for p in face_positions]
    all_top = [p['top'] for p in face_positions]
    all_bottom = [p['bottom'] for p in face_positions]
    all_left = [p['left'] for p in face_positions]
    all_right = [p['right'] for p in face_positions]
    
    median_cx = np.median(all_cx)
    median_cy = np.median(all_cy)
    median_top = np.median(all_top)
    median_bottom = np.median(all_bottom)
    median_left = np.median(all_left)
    median_right = np.median(all_right)
    
    person_min_x = median_left
    person_max_x = median_right
    person_min_y = median_top
    person_max_y = median_bottom
    person_span_x = person_max_x - person_min_x
    person_span_y = person_max_y - person_min_y
    
    is_closeup = person_span_y > video_height * 0.6
    
    if is_closeup:
        pad_x = max(int(person_span_x * 0.15), MIN_SAFETY_MARGIN)
        pad_y = max(int(person_span_y * 0.20), MIN_SAFETY_MARGIN)
    else:
        pad_x = max(int(person_span_x * PADDING_X_FRAC), MIN_SAFETY_MARGIN)
        pad_y = max(int(person_span_y * PADDING_Y_FRAC), MIN_SAFETY_MARGIN)
    
    person_box_left = max(0, person_min_x - pad_x)
    person_box_right = min(video_width, person_max_x + pad_x)
    person_box_top = max(0, person_min_y - pad_y)
    person_box_bottom = min(video_height, person_max_y + pad_y)
    
    person_center_x = median_cx
    person_center_y = median_cy
    
    if is_closeup:
        crop_x = int(person_center_x - crop_width / 2)
        crop_y = int(person_center_y - crop_height * 0.45)
    else:
        crop_x = int(person_center_x - crop_width / 2)
        crop_y = int(person_center_y - crop_height * VERTICAL_BIAS)
    
    # Ensure person is fully visible
    if person_box_left < crop_x + MIN_SAFETY_MARGIN:
        crop_x = int(person_box_left - MIN_SAFETY_MARGIN)
    if person_box_right > crop_x + crop_width - MIN_SAFETY_MARGIN:
        crop_x = int(person_box_right - crop_width + MIN_SAFETY_MARGIN)
    if person_box_top < crop_y + MIN_SAFETY_MARGIN:
        crop_y = int(person_box_top - MIN_SAFETY_MARGIN)
    if person_box_bottom > crop_y + crop_height - MIN_SAFETY_MARGIN:
        crop_y = int(person_box_bottom - crop_height + MIN_SAFETY_MARGIN)
    
    crop_x = max(0, min(crop_x, video_width - crop_width))
    crop_y = max(0, min(crop_y, video_height - crop_height))
    
    return crop_x, crop_y

def process_video(video_path, task_id, num_clips=5):
    """Process video and create clips in background."""
    try:
        processing_status[task_id] = {
            'status': 'processing',
            'progress': 0,
            'message': 'Loading model...',
            'clips': []
        }
        
        # Load YOLO model
        model = YOLO('yolov8n.pt')
        
        processing_status[task_id]['progress'] = 10
        processing_status[task_id]['message'] = 'Analyzing video...'
        
        # Get video info
        cap = cv2.VideoCapture(str(video_path))
        video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_duration = total_frames / fps if fps > 0 else 0
        cap.release()
        
        processing_status[task_id]['progress'] = 25
        processing_status[task_id]['message'] = 'Calculating clip dimensions...'
        
        # Calculate crop dimensions for 9:16
        target_aspect = 9 / 16
        if video_width / video_height > target_aspect:
            crop_height = video_height
            crop_width = int(crop_height * target_aspect)
        else:
            crop_width = video_width
            crop_height = int(crop_width / target_aspect)
        
        crop_width = int(crop_width * ZOOM_OUT_FACTOR)
        crop_height = int(crop_height * ZOOM_OUT_FACTOR)
        
        processing_status[task_id]['progress'] = 30
        
        # Create clips
        clips_created = []
        for i in range(num_clips):
            progress = i / (num_clips - 1) if num_clips > 1 else 0.5
            timestamp = video_duration * progress
            start_time = max(0, timestamp - CLIP_DURATION / 2)
            
            if start_time + CLIP_DURATION > video_duration:
                start_time = max(0, video_duration - CLIP_DURATION)
            
            output_file = OUTPUT_FOLDER / f"clip_{task_id}_{i+1:02d}.mp4"
            
            processing_status[task_id]['progress'] = 30 + int((i / num_clips) * 65)
            processing_status[task_id]['message'] = f'Creating clip {i+1}/{num_clips}...'
            
            # Get optimal crop position
            crop_x, crop_y = get_smart_crop_for_clip(
                str(video_path), start_time, CLIP_DURATION,
                crop_width, crop_height, fps, video_width, video_height, model
            )
            
            # Build FFmpeg command
            vf_filter = f"crop={crop_width}:{crop_height}:{crop_x}:{crop_y},scale=1080:1920"
            
            cmd = [
                'ffmpeg', '-y', '-loglevel', 'error',
                '-ss', str(start_time),
                '-i', str(video_path),
                '-t', str(CLIP_DURATION),
                '-vf', vf_filter,
                '-c:v', 'libx264',
                '-preset', 'fast',
                '-crf', '22',
                '-c:a', 'aac',
                '-b:a', '128k',
                '-movflags', '+faststart',
                str(output_file)
            ]
            
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            
            clips_created.append({
                'filename': output_file.name,
                'path': str(output_file),
                'size': output_file.stat().st_size,
                'duration': CLIP_DURATION,
                'index': i + 1
            })
        
        processing_status[task_id] = {
            'status': 'completed',
            'progress': 100,
            'message': 'All clips created successfully!',
            'clips': clips_created
        }
        
    except Exception as e:
        processing_status[task_id] = {
            'status': 'error',
            'progress': 0,
            'message': f'Error: {str(e)}',
            'clips': []
        }

@app.route('/')
def index():
    """Serve the HTML file."""
    return send_file('templates/create_clips_ui.html')

@app.route('/upload', methods=['POST'])
def upload_video():
    """Handle video upload."""
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    file = request.files['video']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Allowed: MP4, MOV, AVI, WebM'}), 400
    
    # Generate unique task ID
    task_id = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Save uploaded file
    filename = secure_filename(file.filename)
    video_path = UPLOAD_FOLDER / f"{task_id}_{filename}"
    file.save(video_path)
    
    # Get number of clips to create (default 5)
    num_clips = int(request.form.get('num_clips', 5))
    
    # Start processing in background thread
    thread = threading.Thread(target=process_video, args=(video_path, task_id, num_clips))
    thread.start()
    
    return jsonify({
        'task_id': task_id,
        'message': 'Video uploaded successfully. Processing started.'
    })

@app.route('/status/<task_id>', methods=['GET'])
def get_status(task_id):
    """Get processing status."""
    if task_id not in processing_status:
        return jsonify({'error': 'Task not found'}), 404
    
    return jsonify(processing_status[task_id])

@app.route('/download/<filename>', methods=['GET'])
def download_clip(filename):
    """Download a generated clip."""
    try:
        return send_from_directory(OUTPUT_FOLDER, filename, as_attachment=True)
    except FileNotFoundError:
        return jsonify({'error': 'File not found'}), 404

@app.route('/clips/<task_id>', methods=['GET'])
def get_clips(task_id):
    """Get all clips for a task."""
    if task_id not in processing_status:
        return jsonify({'error': 'Task not found'}), 404
    
    status = processing_status[task_id]
    
    if status['status'] != 'completed':
        return jsonify({'error': 'Processing not completed'}), 400
    
    return jsonify({
        'clips': status['clips'],
        'count': len(status['clips'])
    })

if __name__ == '__main__':
    print("=" * 70)
    print("AI REEL GENERATOR - BACKEND SERVER")
    print("=" * 70)
    print(f"Upload folder: {UPLOAD_FOLDER}")
    print(f"Output folder: {OUTPUT_FOLDER}")
    print(f"Starting server on http://localhost:5000")
    print("=" * 70)
    
    app.run(
    debug=False,
    use_reloader=False,
    threaded=True,
    host='0.0.0.0',
    port=5000
    )
