# Advanced Lane Finding - Setup Guide

This guide will help you set up the development environment for the Advanced Lane Finding project.

## Prerequisites

- Python 3.11 or higher
- Git
- FFmpeg (for video processing)

## Installation Steps

### 1. Clone the Repository

```bash
git clone <repository-url>
cd Advanced-Lane-Finding
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
```

### 3. Activate the Virtual Environment

**On Linux/Mac:**
```bash
source venv/bin/activate
```

**On Windows:**
```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Verify Installation

```bash
python -c "import numpy; import cv2; import matplotlib; import moviepy; print('All dependencies installed successfully!')"
```

## Running the Project

### Running the Jupyter Notebook

1. Start Jupyter Notebook:
   ```bash
   jupyter notebook
   ```

2. Open `Advances-Lane-Lines.ipynb` in your browser

3. Run the cells sequentially to:
   - Calibrate the camera
   - Process test images
   - Apply lane detection on videos

### Project Structure

```
Advanced-Lane-Finding/
├── Advances-Lane-Lines.ipynb    # Main Jupyter notebook with all code
├── camera_cal/                   # Camera calibration images (chessboard)
├── test_images/                  # Test images for lane detection
├── output_images/                # Output images from pipeline stages
├── project_video.mp4             # Main video to process
├── challenge_video.mp4           # Challenge video (optional)
├── harder_challenge_video.mp4    # Harder challenge video (optional)
├── calibration.p                 # Saved camera calibration data
├── requirements.txt              # Python dependencies
├── README.md                     # Project description
└── SETUP.md                      # This file
```

## Key Dependencies

- **NumPy (1.24.3)**: Numerical computing
- **OpenCV (4.8.1)**: Computer vision operations
- **Matplotlib (3.7.2)**: Plotting and visualization
- **Pillow (10.0.0)**: Image processing
- **MoviePy (1.0.3)**: Video processing
- **Jupyter**: Interactive notebook environment
- **ipywidgets**: Interactive widgets for parameter tuning

## Pipeline Overview

The lane detection pipeline consists of the following steps:

1. **Camera Calibration**: Compute calibration matrix using chessboard images
2. **Distortion Correction**: Apply undistortion to images
3. **Color & Gradient Thresholding**: Create binary image highlighting lane lines
4. **Perspective Transform**: Warp to bird's-eye view
5. **Lane Detection**: Identify lane pixels using sliding window
6. **Polynomial Fitting**: Fit curves to detected lane pixels
7. **Curvature Calculation**: Compute lane curvature and vehicle position
8. **Lane Overlay**: Draw detected lane back onto original image

## Troubleshooting

### FFmpeg Not Found

If you encounter FFmpeg errors when processing videos:

**Linux:**
```bash
sudo apt-get install ffmpeg
```

**Mac:**
```bash
brew install ffmpeg
```

**Windows:**
Download from https://ffmpeg.org/download.html and add to PATH

### Qt Backend Issues

If you encounter Qt-related errors with matplotlib:

```bash
pip install PyQt5
```

Or switch to a different backend by adding this at the top of your script:
```python
import matplotlib
matplotlib.use('Agg')  # or 'TkAgg'
```

### Import Errors

If you encounter import errors, ensure your virtual environment is activated:
```bash
which python  # Should point to venv/bin/python
```

## Additional Resources

- [OpenCV Documentation](https://docs.opencv.org/)
- [Udacity Self-Driving Car Nanodegree](https://www.udacity.com/course/self-driving-car-engineer-nanodegree--nd013)
- [Camera Calibration Tutorial](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)

## Contributing

When contributing to this project:

1. Create a new branch for your feature
2. Make your changes
3. Test thoroughly with all provided videos
4. Submit a pull request with clear description

## License

See LICENSE file for details.
