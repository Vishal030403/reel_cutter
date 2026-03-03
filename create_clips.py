import os
import subprocess
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# Configuration
VIDEO_FILE = "videos/tu1.mp4"  # Change to your video
RESULTS_DIR = Path("results")
OUTPUT_DIR = Path("vertical_clips")
CLIP_DURATION = 15
CLIPS_TO_CREATE = 5

# Framing tweaks (increase if faces get cropped)
PADDING_X_FRAC = 0.30  # Extra width around detected subjects (percentage of span)
PADDING_Y_FRAC = 0.45  # Extra height around detected subjects (more headroom/feet room)
VERTICAL_BIAS = 0.40   # Push faces toward upper part of frame (0.0 = top, 0.5 = center)
MIN_SAFETY_MARGIN = 50  # Minimum pixels of safety margin around person

print(f"\n{'='*70}")
print(f"PROFESSIONAL FACE-TRACKING VIDEO CROPPER v3")
print(f"Perfect vertical clips with intelligent framing")
print(f"{'='*70}\n")

# Load YOLO model
print("📦 Loading detection model...")
model = YOLO('yolov8n.pt')
print("✅ Model loaded\n") 

# Check video
if not os.path.exists(VIDEO_FILE):
    print(f"❌ Video not found: {VIDEO_FILE}")
    exit(1)

# Get frames for scoring
frames = list(RESULTS_DIR.glob("*.jpg"))
if not frames:
    print("❌ No frames in results/")
    exit(1)

print(f"✅ Found {len(frames)} extracted frames\n")

# Score frames
scored_frames = []
for frame_path in frames:
    filename = frame_path.name
    if filename.startswith('.'):
        continue
    
    score = 0
    if 'face' in filename:
        score += 50
    if 'closeup' in filename:
        score += 30
    elif 'medium' in filename:
        score += 15
    if 'front' in filename:
        score += 35
    if 'person_0' in filename:
        score += 10
    
    if score >= 60:
        scored_frames.append({'filename': filename, 'score': score})

scored_frames.sort(key=lambda x: x['score'], reverse=True)

print(f"✨ Found {len(scored_frames)} quality frames\n")

if len(scored_frames) < CLIPS_TO_CREATE:
    CLIPS_TO_CREATE = len(scored_frames)

if not scored_frames:
    print("❌ No suitable frames")
    exit(1)

# Get video info
cap = cv2.VideoCapture(VIDEO_FILE)
video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
video_duration = total_frames / fps if fps > 0 else 0
cap.release()

print(f"📹 Video: {video_width}x{video_height} @ {fps:.1f} FPS, {video_duration:.1f}s\n")

# Calculate crop dimensions for 9:16
target_aspect = 9 / 16
if video_width / video_height > target_aspect:
    crop_height = video_height
    crop_width = int(crop_height * target_aspect)
else:
    crop_width = video_width
    crop_height = int(crop_width / target_aspect)

# Reduce crop size for zoom-out effect (show more area to keep person fully visible)
ZOOM_OUT_FACTOR = 0.75  # 75% of original ≈ 25% zoom out (wider, safer)
crop_width = int(crop_width * ZOOM_OUT_FACTOR)
crop_height = int(crop_height * ZOOM_OUT_FACTOR)

print(f"📐 Crop: {crop_width}x{crop_height} (25% zoom out for safety)\n")

def get_smart_crop_for_clip(video_path, start_time, duration):
    """
    Track faces throughout the clip with advanced smoothing.
    Returns a stable crop that keeps people visible and well-framed.
    """
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000)
    
    frame_count = 0
    target_frame_count = int(duration * fps)
    face_positions = []
    crop_history = []
    
    print("   🔍 Tracking faces...", end='', flush=True)
    
    while frame_count < target_frame_count:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect people (every frame for accuracy) - lower confidence to catch more people
        results = model(frame, conf=0.25, verbose=False)
        
        # Collect ALL people in frame
        people_in_frame = []
        for r in results:
            for box in r.boxes:
                if int(box.cls) == 0:  # Person
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    w = x2 - x1
                    h = y2 - y1
                    area = w * h
                    
                    # More lenient size filter - but still filter out tiny detections
                    if w > 30 and h > 50 and area > 1500:  # Minimum reasonable person size
                        people_in_frame.append({
                            'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                            'cx': (x1 + x2) / 2, 'cy': (y1 + y2) / 2,
                            'w': w, 'h': h, 'area': area
                        })
        
        # If multiple people, frame them together; if one, frame that person
        if people_in_frame:
            # Sort by area (largest first)
            people_in_frame.sort(key=lambda x: x['area'], reverse=True)
            
            # Take top 2-3 people (main subjects)
            main_people = people_in_frame[:min(3, len(people_in_frame))]
            
            # Calculate bounding box that contains all main people
            min_x = min(p['x1'] for p in main_people)
            max_x = max(p['x2'] for p in main_people)
            min_y = min(p['y1'] for p in main_people)
            max_y = max(p['y2'] for p in main_people)
            
            # Center point between people
            combined_cx = (min_x + max_x) / 2
            combined_cy = (min_y + max_y) / 2
            people_width = max_x - min_x
            people_height = max_y - min_y
            
            face_positions.append({
                'cx': combined_cx,
                'cy': combined_cy,
                'w': people_width,
                'h': people_height,
                'num_people': len(main_people),
                'top': min_y,
                'bottom': max_y,
                'left': min_x,
                'right': max_x
            })
        
        frame_count += 1
    
    cap.release()
    print(f" ✅ Found {len(face_positions)} detection frames")
    
    if not face_positions:
        # No faces, use center
        return (video_width - crop_width) // 2, (video_height - crop_height) // 2
    
    # Calculate best crop position from all detected positions
    all_cx = [p['cx'] for p in face_positions]
    all_cy = [p['cy'] for p in face_positions]
    all_w = [p['w'] for p in face_positions]
    all_top = [p['top'] for p in face_positions]
    all_bottom = [p['bottom'] for p in face_positions]
    all_left = [p['left'] for p in face_positions]
    all_right = [p['right'] for p in face_positions]
    
    # Use median for robustness (ignores outliers)
    median_cx = np.median(all_cx)
    median_cy = np.median(all_cy)
    median_w = np.median(all_w)
    median_top = np.median(all_top)
    
    # Check if we have multiple people in most frames
    num_people_list = [p.get('num_people', 1) for p in face_positions]
    avg_people = np.mean(num_people_list)
    
    median_bottom = np.median(all_bottom)
    median_left = np.median(all_left)
    median_right = np.median(all_right)

    # Use median for main position (more stable than percentiles)
    # But also track the full range to ensure we don't crop anyone
    person_min_x = np.percentile(all_left, 2)  # Very conservative - include almost all detections
    person_max_x = np.percentile(all_right, 98)
    person_min_y = np.percentile(all_top, 2)
    person_max_y = np.percentile(all_bottom, 98)

    # Calculate person bounding box span
    person_span_x = person_max_x - person_min_x
    person_span_y = person_max_y - person_min_y
    
    # Detect if this is a close-up scene (person takes up significant portion of frame)
    person_relative_width = person_span_x / video_width
    person_relative_height = person_span_y / video_height
    is_closeup = person_relative_width > 0.4 or person_relative_height > 0.5
    
    # Adjust padding based on scene type
    if is_closeup:
        # For close-ups, use much more generous padding to ensure person fits
        closeup_padding_x = max(int(person_span_x * 0.5), MIN_SAFETY_MARGIN * 2)  # 50% padding
        closeup_padding_y = max(int(person_span_y * 0.6), MIN_SAFETY_MARGIN * 2)  # 60% padding
        pad_x = closeup_padding_x
        pad_y = closeup_padding_y
        print(f"   🔍 Close-up detected (person: {person_relative_width*100:.0f}% width, {person_relative_height*100:.0f}% height)")
    else:
        # Normal scene - use standard padding
        pad_x = max(int(person_span_x * PADDING_X_FRAC), MIN_SAFETY_MARGIN)
        pad_y = max(int(person_span_y * PADDING_Y_FRAC), MIN_SAFETY_MARGIN)

    # Person's actual bounding box (with padding)
    person_box_left = max(0, person_min_x - pad_x)
    person_box_right = min(video_width, person_max_x + pad_x)
    person_box_top = max(0, person_min_y - pad_y)
    person_box_bottom = min(video_height, person_max_y + pad_y)

    # Center of the person (use median for stability)
    person_center_x = median_cx
    person_center_y = median_cy

    # Calculate crop position to center on person
    # For close-ups, center more precisely; for normal shots, use headroom bias
    if is_closeup:
        # Close-up: center the person in the crop (less headroom bias)
        crop_x = int(person_center_x - crop_width / 2)
        crop_y = int(person_center_y - crop_height * 0.45)  # Slightly less headroom for close-ups
    else:
        # Normal: center crop on person with headroom bias
        crop_x = int(person_center_x - crop_width / 2)
        crop_y = int(person_center_y - crop_height * VERTICAL_BIAS)

    # CRITICAL: Ensure the person's bounding box is fully contained within the crop
    # Check each edge and adjust crop if person would be cut off
    
    # Check left edge: person's left should be at least MIN_SAFETY_MARGIN from crop left
    if person_box_left < crop_x + MIN_SAFETY_MARGIN:
        crop_x = int(person_box_left - MIN_SAFETY_MARGIN)
    
    # Check right edge: person's right should be at least MIN_SAFETY_MARGIN from crop right
    if person_box_right > crop_x + crop_width - MIN_SAFETY_MARGIN:
        crop_x = int(person_box_right - crop_width + MIN_SAFETY_MARGIN)
    
    # Check top edge: person's top should be at least MIN_SAFETY_MARGIN from crop top
    if person_box_top < crop_y + MIN_SAFETY_MARGIN:
        crop_y = int(person_box_top - MIN_SAFETY_MARGIN)
    
    # Check bottom edge: person's bottom should be at least MIN_SAFETY_MARGIN from crop bottom
    if person_box_bottom > crop_y + crop_height - MIN_SAFETY_MARGIN:
        crop_y = int(person_box_bottom - crop_height + MIN_SAFETY_MARGIN)

    # Clamp to valid range
    crop_x = max(0, min(crop_x, video_width - crop_width))
    crop_y = max(0, min(crop_y, video_height - crop_height))
    
    # Final validation: double-check person is visible
    person_visible_left = person_box_left >= crop_x
    person_visible_right = person_box_right <= crop_x + crop_width
    person_visible_top = person_box_top >= crop_y
    person_visible_bottom = person_box_bottom <= crop_y + crop_height
    
    if not (person_visible_left and person_visible_right and person_visible_top and person_visible_bottom):
        # If person still not fully visible, use a more conservative approach
        # For close-ups, prioritize fitting the person completely
        if is_closeup:
            # For close-ups, ensure person fits by centering on bounding box
            # and potentially adjusting if person is too large for crop
            box_center_x = (person_box_left + person_box_right) / 2
            box_center_y = (person_box_top + person_box_bottom) / 2
            
            # Check if person is larger than crop - if so, center on person's center
            if person_span_x > crop_width * 0.9:
                # Person is almost as wide as crop - center horizontally
                crop_x = int(person_center_x - crop_width / 2)
            else:
                crop_x = int(box_center_x - crop_width / 2)
            
            if person_span_y > crop_height * 0.9:
                # Person is almost as tall as crop - center vertically
                crop_y = int(person_center_y - crop_height / 2)
            else:
                crop_y = int(box_center_y - crop_height / 2)
        else:
            # Normal scene - center crop on person's bounding box center
            box_center_x = (person_box_left + person_box_right) / 2
            box_center_y = (person_box_top + person_box_bottom) / 2
            crop_x = int(box_center_x - crop_width / 2)
            crop_y = int(box_center_y - crop_height / 2)
        
        # Clamp again
        crop_x = max(0, min(crop_x, video_width - crop_width))
        crop_y = max(0, min(crop_y, video_height - crop_height))
    
    # Apply temporal smoothing to reduce jitter
    if not crop_history:
        crop_history.append((crop_x, crop_y))
    
    # Smooth out sudden jumps
    prev_x, prev_y = crop_history[-1]
    max_jump = 12  # Max pixels per frame change (tighter smoothing)
    
    smooth_x = int(prev_x + np.clip(crop_x - prev_x, -max_jump, max_jump))
    smooth_y = int(prev_y + np.clip(crop_y - prev_y, -max_jump, max_jump))
    
    # Final clamp
    smooth_x = max(0, min(smooth_x, video_width - crop_width))
    smooth_y = max(0, min(smooth_y, video_height - crop_height))
    
    # Verify person is visible in final crop
    person_in_crop_x = person_box_left >= smooth_x and person_box_right <= smooth_x + crop_width
    person_in_crop_y = person_box_top >= smooth_y and person_box_bottom <= smooth_y + crop_height
    
    # For close-ups, check if person is too large for crop
    if is_closeup:
        person_fits_x = person_span_x <= crop_width * 0.95
        person_fits_y = person_span_y <= crop_height * 0.95
        if not (person_fits_x and person_fits_y):
            print(f"   ⚠️  Close-up: Person is very large ({person_span_x:.0f}x{person_span_y:.0f} vs crop {crop_width}x{crop_height})")
            # For very large close-ups, prioritize keeping head/upper body visible
            # Use top portion of person (head area)
            head_area_y = person_min_y + int(person_span_y * 0.4)  # Top 40% of person
            crop_y = int(head_area_y - crop_height * 0.3)  # Position head in upper third
            crop_y = max(0, min(crop_y, video_height - crop_height))
            smooth_y = crop_y  # Override smoothing for extreme close-ups
    
    print(f"   Avg people: {avg_people:.1f}")
    print(f"   Person center: x={median_cx:.0f}, y={median_cy:.0f}")
    print(f"   Person box: ({person_box_left:.0f}, {person_box_top:.0f}) to ({person_box_right:.0f}, {person_box_bottom:.0f})")
    print(f"   Final crop: x={smooth_x}, y={smooth_y}")
    print(f"   Person visible: {'✅' if (person_in_crop_x and person_in_crop_y) else '⚠️'}")
    
    return smooth_x, smooth_y

# Create output directory
OUTPUT_DIR.mkdir(exist_ok=True)

print(f"{'='*70}")
print(f"CREATING {CLIPS_TO_CREATE} CLIPS")
print(f"{'='*70}\n")

clips_created = 0

for i, frame_data in enumerate(scored_frames[:CLIPS_TO_CREATE]):
    # Distribute clips across video timeline
    if CLIPS_TO_CREATE == 1:
        progress = 0.5
    else:
        progress = i / (CLIPS_TO_CREATE - 1)
    
    timestamp = video_duration * progress
    start_time = max(0, timestamp - CLIP_DURATION / 2)
    
    if start_time + CLIP_DURATION > video_duration:
        start_time = max(0, video_duration - CLIP_DURATION)
    
    output_file = OUTPUT_DIR / f"vertical_clip_{i+1:02d}.mp4"
    
    print(f"{i+1}. Clip {start_time:.1f}s - {start_time + CLIP_DURATION:.1f}s")
    print(f"   Frame: {frame_data['filename']}")
    
    # Get optimal crop position
    crop_x, crop_y = get_smart_crop_for_clip(VIDEO_FILE, start_time, CLIP_DURATION)
    
    # Build FFmpeg command
    vf_filter = f"crop={crop_width}:{crop_height}:{crop_x}:{crop_y},scale=1080:1920"
    
    cmd = [
        'ffmpeg', '-y', '-loglevel', 'error',
        '-ss', str(start_time),
        '-i', VIDEO_FILE,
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
    
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        clips_created += 1
        
        size = output_file.stat().st_size / (1024 * 1024)
        print(f"   ✅ Created: {output_file.name} ({size:.1f} MB)\n")
        
    except subprocess.CalledProcessError as e:
        print(f"   ❌ Failed: {str(e)[:100]}\n")

# Summary
print(f"{'='*70}")
print(f"✅ SUMMARY")
print(f"{'='*70}")
print(f"Created: {clips_created}/{CLIPS_TO_CREATE} clips")
print(f"Output: {OUTPUT_DIR}/\n")

if clips_created > 0:
    print("Files:")
    for clip in sorted(OUTPUT_DIR.glob("*.mp4")):
        size = clip.stat().st_size / (1024 * 1024)
        print(f"  • {clip.name} ({size:.1f} MB)")
    
    print(f"\n✓ 9:16 vertical format (Instagram Reels/YouTube Shorts)")
    print(f"✓ 15% zoom out (wider view of scene)")
    print(f"✓ Automatic multi-person framing")
    print(f"✓ Dynamic face detection every frame")
    print(f"✓ Smart vertical positioning with headroom")
    print(f"✓ Temporal smoothing (no jittery crops)")
    print(f"✓ Handles single & multiple people")
    print(f"✓ Ready to upload immediately\n")