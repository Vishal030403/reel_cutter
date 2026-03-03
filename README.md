# AI Reel Generator

A professional AI-powered tool to transform standard landscape videos into high-quality, face-tracked vertical clips (9:16) suitable for Instagram Reels, YouTube Shorts, and TikTok.

## 🚀 Features

- **Intelligent Face Tracking**: Uses YOLOv8 to detect and track human subjects throughout the video.
- **Smart Framing**: Automatically calculates the best crop position to keep subjects centered with professional headroom.
- **9:16 Vertical Output**: Perfectly formatted for modern social media platforms.
- **Temporal Smoothing**: Eliminates jittery camera movements for a stable viewing experience.
- **Multi-Person Support**: Intelligently frames multiple subjects when they appear together.
- **Web Interface**: Easy-to-use Flask-based UI for uploading videos and downloading generated clips.

## 🛠️ Prerequisites

- **Python**: 3.8 or higher.
- **FFmpeg**: Must be installed and available in your system's PATH.
- **YOLOv8 Weights**: `yolov8n.pt` (automatically downloaded on first run).

## 📦 Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd tata_play
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Usage

### Running the Web Server

Start the Flask backend:
```bash
python app.py
```
Open your browser and navigate to `http://localhost:5000`.

### Running the CLI Script

For batch processing or direct control, you can use the standalone script:
```bash
python create_clips.py
```
*(Note: Edit the `VIDEO_FILE` variable in `create_clips.py` to point to your input video.)*

## 📂 Project Structure

- `app.py`: Flask backend server.
- `create_clips.py`: Core logic for video tracking and cropping.
- `templates/`: HTML templates for the web interface.
- `requirements.txt`: Python package dependencies.
- `uploads/`: (Ignored) Storage for uploaded videos.
- `output_clips/`: (Ignored) Storage for generated vertical clips.
- `results/`: (Ignored) Temporary analysis data.

## 🛡️ License

This project is licensed under the MIT License.
