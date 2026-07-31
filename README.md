# Jumpshot AI Coach

Jumpshot AI Coach is a computer-vision application that analyzes a basketball player's shooting mechanics from an uploaded video.

## Live Demo

A public demo link will be added after deployment.

## What It Measures

- Shooting elbow angle
- Knee bend during the loading phase
- Knee extension at release
- Torso lean
- Estimated release height
- Follow-through position

## How It Works

The application uses:

- Python
- MediaPipe pose estimation
- OpenCV video processing
- NumPy for angle calculations
- Streamlit for the user interface

The program identifies body landmarks frame by frame, estimates the loading, release, and follow-through phases of the shot, and generates mechanics-based feedback.

## Current Limitations

This version tracks the player's body but does not yet track the basketball. The release frame is therefore estimated from wrist height, wrist movement, and elbow extension.

The mechanics score is intended as an experimental coaching tool and is not a medical assessment or a universal measure of shooting ability.

## Future Improvements

- Detect and track the basketball
- Calculate ball-release angle and trajectory
- Compare made shots with missed shots
- Analyze several shots for consistency
- Add front-view elbow and foot-alignment measurements
- Train the feedback system using coach-labeled shot data

## Running Locally

Install the required packages:

```bash
python -m pip install -r requirements.txt# Jumpshot-ai-coach
AI-powered basketball jumpshot analysis using pose estimation and computer vision.
