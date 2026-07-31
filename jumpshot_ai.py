import math
import tempfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st


# ---------------------------------------------------------
# PAGE SETUP
# ---------------------------------------------------------

st.set_page_config(
    page_title="Jumpshot AI Coach",
    page_icon="🏀",
    layout="wide",
)

st.title("🏀 Jumpshot AI Coach")

st.write(
    "Upload a short basketball jumpshot video. "
    "The app will track your body, estimate your release, "
    "measure key shooting angles, and suggest improvements."
)

st.warning(
    "This version tracks your body but does not track the basketball. "
    "The release frame is an estimate."
)


# ---------------------------------------------------------
# MEDIAPIPE SETUP
# ---------------------------------------------------------

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def calculate_angle(point_a, point_b, point_c):
    """
    Calculates angle ABC in degrees.
    point_b is the middle joint.
    """

    a = np.array(point_a, dtype=float)
    b = np.array(point_b, dtype=float)
    c = np.array(point_c, dtype=float)

    vector_1 = a - b
    vector_2 = c - b

    denominator = np.linalg.norm(vector_1) * np.linalg.norm(vector_2)

    if denominator == 0:
        return None

    cosine_angle = np.dot(vector_1, vector_2) / denominator
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

    angle = np.degrees(np.arccos(cosine_angle))

    return float(angle)


def landmark_point(landmarks, landmark_name):
    landmark = landmarks[landmark_name.value]

    return (
        landmark.x,
        landmark.y,
    )


def landmark_visibility(landmarks, landmark_name):
    return landmarks[landmark_name.value].visibility


def midpoint(point_a, point_b):
    return (
        (point_a[0] + point_b[0]) / 2,
        (point_a[1] + point_b[1]) / 2,
    )


def torso_lean_angle(shoulder_midpoint, hip_midpoint):
    """
    Measures how far the torso leans away from vertical.
    """

    torso_vector = np.array(
        [
            shoulder_midpoint[0] - hip_midpoint[0],
            shoulder_midpoint[1] - hip_midpoint[1],
        ],
        dtype=float,
    )

    vertical_vector = np.array([0.0, -1.0])

    denominator = np.linalg.norm(torso_vector)

    if denominator == 0:
        return None

    cosine_angle = np.dot(torso_vector, vertical_vector) / denominator
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

    return float(np.degrees(np.arccos(cosine_angle)))


def add_text_box(frame, lines, release_frame=False):
    overlay = frame.copy()

    box_height = 50 + (30 * len(lines))

    cv2.rectangle(
        overlay,
        (15, 15),
        (540, box_height),
        (0, 0, 0),
        -1,
    )

    frame = cv2.addWeighted(
        overlay,
        0.72,
        frame,
        0.28,
        0,
    )

    title = "ESTIMATED RELEASE" if release_frame else "JUMPSHOT AI"

    title_color = (
        (0, 220, 255)
        if release_frame
        else (255, 255, 255)
    )

    cv2.putText(
        frame,
        title,
        (30, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        title_color,
        2,
        cv2.LINE_AA,
    )

    y_position = 82

    for line in lines:
        cv2.putText(
            frame,
            line,
            (30, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        y_position += 30

    return frame


def create_feedback(
    release_elbow_angle,
    release_knee_angle,
    loading_knee_angle,
    release_torso_lean,
    wrist_above_eye,
    follow_through_elbow,
):
    score = 100
    strengths = []
    improvements = []

    if release_elbow_angle is not None:
        if release_elbow_angle < 135:
            score -= 15

            improvements.append(
                "Your shooting arm is still bent at the estimated release. "
                "Try extending upward through the ball."
            )

        elif release_elbow_angle > 178:
            score -= 5

            improvements.append(
                "Your elbow appears almost locked. Keep the release fluid "
                "instead of forcing the arm completely straight."
            )

        else:
            strengths.append(
                "Your shooting-arm extension is in a useful range."
            )

    if wrist_above_eye:
        strengths.append(
            "Your estimated release point reaches at least eye level."
        )

    else:
        score -= 15

        improvements.append(
            "Your estimated release is below eye level. "
            "Try bringing the ball upward through your shooting-side eyebrow."
        )

    if loading_knee_angle is not None:
        if loading_knee_angle > 155:
            score -= 15

            improvements.append(
                "You use very little knee bend during the load. "
                "Add a small controlled dip so your power begins from the floor."
            )

        elif loading_knee_angle < 80:
            score -= 7

            improvements.append(
                "Your loading dip is very deep. "
                "A slightly shallower dip may make the shot quicker and easier to repeat."
            )

        else:
            strengths.append(
                "You create a visible lower-body load before the shot."
            )

    if release_knee_angle is not None:
        if release_knee_angle < 145:
            score -= 15

            improvements.append(
                "Your knees are still bent at release. "
                "Work on extending your legs as the ball rises."
            )

        else:
            strengths.append(
                "Your legs are mostly extended at the estimated release."
            )

    if release_torso_lean is not None:
        if release_torso_lean > 18:
            score -= 12

            improvements.append(
                "Your torso leans noticeably during release. "
                "Try keeping your chest and hips more vertically stacked."
            )

        else:
            strengths.append(
                "Your torso stays reasonably upright during release."
            )

    if follow_through_elbow is not None:
        if follow_through_elbow < 145:
            score -= 10

            improvements.append(
                "Your shooting arm bends quickly after release. "
                "Hold your follow-through briefly with your elbow high."
            )

        else:
            strengths.append(
                "You maintain useful arm extension into your follow-through."
            )

    score = max(0, min(100, round(score)))

    if not improvements:
        improvements.append(
            "No major issue crossed the app's basic thresholds. "
            "Analyze several makes and misses to check your consistency."
        )

    return score, strengths, improvements


# ---------------------------------------------------------
# SIDEBAR CONTROLS
# ---------------------------------------------------------

st.sidebar.header("Shot information")

shooting_hand = st.sidebar.radio(
    "Shooting hand",
    ["Right", "Left"],
)

camera_view = st.sidebar.selectbox(
    "Camera view",
    [
        "Side view",
        "Front view",
        "45-degree view",
    ],
)

st.sidebar.markdown(
    """
### Best recording setup

- Record one shot
- Keep your entire body visible
- Include both feet and your shooting hand
- Keep the camera still
- Use good lighting
- Keep the clip under 20 seconds
"""
)


# ---------------------------------------------------------
# VIDEO UPLOAD
# ---------------------------------------------------------

uploaded_video = st.file_uploader(
    "Upload your jumpshot video",
    type=["mp4", "mov", "m4v", "avi"],
)

if uploaded_video is not None:
    st.video(uploaded_video)

    analyze_button = st.button(
        "Analyze my jumpshot",
        type="primary",
        use_container_width=True,
    )

    if analyze_button:
        progress_bar = st.progress(
            0,
            text="Preparing your video...",
        )

        temporary_directory = Path(
            tempfile.mkdtemp(prefix="jumpshot_ai_")
        )

        input_extension = (
            Path(uploaded_video.name).suffix.lower()
            or ".mp4"
        )

        input_path = (
            temporary_directory
            / f"uploaded_video{input_extension}"
        )

        input_path.write_bytes(
            uploaded_video.getbuffer()
        )

        output_path = (
            temporary_directory
            / "analyzed_jumpshot.mp4"
        )

        video_capture = cv2.VideoCapture(
            str(input_path)
        )

        if not video_capture.isOpened():
            st.error(
                "The video could not be opened. "
                "Try converting it to an MP4 video."
            )

            st.stop()

        fps = video_capture.get(
            cv2.CAP_PROP_FPS
        )

        if fps is None or fps <= 1:
            fps = 30.0

        frame_count = int(
            video_capture.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        frame_width = int(
            video_capture.get(
                cv2.CAP_PROP_FRAME_WIDTH
            )
        )

        frame_height = int(
            video_capture.get(
                cv2.CAP_PROP_FRAME_HEIGHT
            )
        )

        duration = (
            frame_count / fps
            if frame_count > 0
            else 0
        )

        if duration > 20:
            st.error(
                "Please trim the video to 20 seconds or less."
            )

            video_capture.release()
            st.stop()

        video_writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (
                frame_width,
                frame_height,
            ),
        )

        all_frame_data = []
        saved_frames = []

        pose_detector = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        frame_number = 0
        previous_wrist_y = None

        if shooting_hand == "Right":
            shoulder_name = (
                mp_pose.PoseLandmark.RIGHT_SHOULDER
            )

            elbow_name = (
                mp_pose.PoseLandmark.RIGHT_ELBOW
            )

            wrist_name = (
                mp_pose.PoseLandmark.RIGHT_WRIST
            )

            hip_name = (
                mp_pose.PoseLandmark.RIGHT_HIP
            )

            knee_name = (
                mp_pose.PoseLandmark.RIGHT_KNEE
            )

            ankle_name = (
                mp_pose.PoseLandmark.RIGHT_ANKLE
            )

            eye_name = (
                mp_pose.PoseLandmark.RIGHT_EYE
            )

        else:
            shoulder_name = (
                mp_pose.PoseLandmark.LEFT_SHOULDER
            )

            elbow_name = (
                mp_pose.PoseLandmark.LEFT_ELBOW
            )

            wrist_name = (
                mp_pose.PoseLandmark.LEFT_WRIST
            )

            hip_name = (
                mp_pose.PoseLandmark.LEFT_HIP
            )

            knee_name = (
                mp_pose.PoseLandmark.LEFT_KNEE
            )

            ankle_name = (
                mp_pose.PoseLandmark.LEFT_ANKLE
            )

            eye_name = (
                mp_pose.PoseLandmark.LEFT_EYE
            )

        while True:
            success, frame = video_capture.read()

            if not success:
                break

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )

            pose_result = pose_detector.process(
                rgb_frame
            )

            frame_information = {
                "frame_number": frame_number,
                "time": frame_number / fps,
                "valid": False,
            }

            original_frame = frame.copy()

            if pose_result.pose_landmarks:
                landmarks = (
                    pose_result
                    .pose_landmarks
                    .landmark
                )

                required_landmarks = [
                    shoulder_name,
                    elbow_name,
                    wrist_name,
                    hip_name,
                    knee_name,
                    ankle_name,
                    eye_name,
                    mp_pose.PoseLandmark.LEFT_SHOULDER,
                    mp_pose.PoseLandmark.RIGHT_SHOULDER,
                    mp_pose.PoseLandmark.LEFT_HIP,
                    mp_pose.PoseLandmark.RIGHT_HIP,
                    mp_pose.PoseLandmark.LEFT_KNEE,
                    mp_pose.PoseLandmark.RIGHT_KNEE,
                    mp_pose.PoseLandmark.LEFT_ANKLE,
                    mp_pose.PoseLandmark.RIGHT_ANKLE,
                ]

                visible = all(
                    landmark_visibility(
                        landmarks,
                        landmark_name,
                    ) > 0.40
                    for landmark_name in required_landmarks
                )

                if visible:
                    shoulder = landmark_point(
                        landmarks,
                        shoulder_name,
                    )

                    elbow = landmark_point(
                        landmarks,
                        elbow_name,
                    )

                    wrist = landmark_point(
                        landmarks,
                        wrist_name,
                    )

                    hip = landmark_point(
                        landmarks,
                        hip_name,
                    )

                    knee = landmark_point(
                        landmarks,
                        knee_name,
                    )

                    ankle = landmark_point(
                        landmarks,
                        ankle_name,
                    )

                    eye = landmark_point(
                        landmarks,
                        eye_name,
                    )

                    left_shoulder = landmark_point(
                        landmarks,
                        mp_pose.PoseLandmark.LEFT_SHOULDER,
                    )

                    right_shoulder = landmark_point(
                        landmarks,
                        mp_pose.PoseLandmark.RIGHT_SHOULDER,
                    )

                    left_hip = landmark_point(
                        landmarks,
                        mp_pose.PoseLandmark.LEFT_HIP,
                    )

                    right_hip = landmark_point(
                        landmarks,
                        mp_pose.PoseLandmark.RIGHT_HIP,
                    )

                    left_knee = landmark_point(
                        landmarks,
                        mp_pose.PoseLandmark.LEFT_KNEE,
                    )

                    right_knee = landmark_point(
                        landmarks,
                        mp_pose.PoseLandmark.RIGHT_KNEE,
                    )

                    left_ankle = landmark_point(
                        landmarks,
                        mp_pose.PoseLandmark.LEFT_ANKLE,
                    )

                    right_ankle = landmark_point(
                        landmarks,
                        mp_pose.PoseLandmark.RIGHT_ANKLE,
                    )

                    elbow_angle = calculate_angle(
                        shoulder,
                        elbow,
                        wrist,
                    )

                    shooting_knee_angle = (
                        calculate_angle(
                            hip,
                            knee,
                            ankle,
                        )
                    )

                    left_knee_angle = (
                        calculate_angle(
                            left_hip,
                            left_knee,
                            left_ankle,
                        )
                    )

                    right_knee_angle = (
                        calculate_angle(
                            right_hip,
                            right_knee,
                            right_ankle,
                        )
                    )

                    knee_angles = [
                        angle
                        for angle in [
                            left_knee_angle,
                            right_knee_angle,
                        ]
                        if angle is not None
                    ]

                    average_knee_angle = (
                        float(np.mean(knee_angles))
                        if knee_angles
                        else None
                    )

                    shoulder_midpoint = midpoint(
                        left_shoulder,
                        right_shoulder,
                    )

                    hip_midpoint = midpoint(
                        left_hip,
                        right_hip,
                    )

                    lean_angle = torso_lean_angle(
                        shoulder_midpoint,
                        hip_midpoint,
                    )

                    wrist_upward_speed = 0

                    if previous_wrist_y is not None:
                        wrist_upward_speed = (
                            previous_wrist_y
                            - wrist[1]
                        ) * fps

                    previous_wrist_y = wrist[1]

                    wrist_above_shoulder = (
                        wrist[1] < shoulder[1]
                    )

                    wrist_above_eye = (
                        wrist[1] < eye[1]
                    )

                    frame_information = {
                        "frame_number": frame_number,
                        "time": frame_number / fps,
                        "valid": True,
                        "elbow_angle": elbow_angle,
                        "shooting_knee_angle": shooting_knee_angle,
                        "average_knee_angle": average_knee_angle,
                        "torso_lean": lean_angle,
                        "wrist_y": wrist[1],
                        "shoulder_y": shoulder[1],
                        "eye_y": eye[1],
                        "wrist_upward_speed": wrist_upward_speed,
                        "wrist_above_shoulder": wrist_above_shoulder,
                        "wrist_above_eye": wrist_above_eye,
                    }

                    mp_drawing.draw_landmarks(
                        frame,
                        pose_result.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                    )

                    overlay_lines = []

                    if elbow_angle is not None:
                        overlay_lines.append(
                            f"Elbow: {elbow_angle:.0f} degrees"
                        )

                    if average_knee_angle is not None:
                        overlay_lines.append(
                            f"Knees: {average_knee_angle:.0f} degrees"
                        )

                    if lean_angle is not None:
                        overlay_lines.append(
                            f"Torso lean: {lean_angle:.0f} degrees"
                        )

                    frame = add_text_box(
                        frame,
                        overlay_lines,
                    )

            all_frame_data.append(
                frame_information
            )

            saved_frames.append(
                original_frame
            )

            video_writer.write(frame)

            frame_number += 1

            if frame_count > 0:
                percentage = min(
                    70,
                    int(
                        70
                        * frame_number
                        / frame_count
                    ),
                )

                progress_bar.progress(
                    percentage,
                    text="Tracking your body position...",
                )

        video_capture.release()
        video_writer.release()
        pose_detector.close()

        valid_frames = [
            index
            for index, data
            in enumerate(all_frame_data)
            if data.get("valid")
        ]

        if not valid_frames:
            st.error(
                "The app could not detect your full body. "
                "Record another clip with your whole body visible."
            )

            st.stop()

        progress_bar.progress(
            75,
            text="Estimating the release frame...",
        )

        release_candidates = []

        for index in valid_frames:
            data = all_frame_data[index]

            elbow_angle = data.get(
                "elbow_angle"
            )

            wrist_y = data.get(
                "wrist_y"
            )

            shoulder_y = data.get(
                "shoulder_y"
            )

            upward_speed = data.get(
                "wrist_upward_speed",
                0,
            )

            if (
                elbow_angle is None
                or wrist_y is None
                or shoulder_y is None
            ):
                continue

            height_score = np.clip(
                (
                    shoulder_y
                    - wrist_y
                ) / 0.28,
                0,
                1,
            )

            extension_score = np.clip(
                (
                    elbow_angle
                    - 115
                ) / 60,
                0,
                1,
            )

            speed_score = np.clip(
                upward_speed / 1.0,
                0,
                1,
            )

            eye_bonus = (
                0.25
                if data.get(
                    "wrist_above_eye"
                )
                else 0
            )

            total_score = (
                0.48 * height_score
                + 0.37 * extension_score
                + 0.15 * speed_score
                + eye_bonus
            )

            release_candidates.append(
                (
                    total_score,
                    index,
                )
            )

        if release_candidates:
            release_index = max(
                release_candidates
            )[1]

        else:
            release_index = valid_frames[
                len(valid_frames) // 2
            ]

        release_index = max(
            valid_frames[0],
            release_index
            - max(
                1,
                round(0.05 * fps),
            ),
        )

        frames_before_release = [
            index
            for index in valid_frames
            if (
                index <= release_index
                and all_frame_data[index].get(
                    "average_knee_angle"
                )
                is not None
            )
        ]

        if frames_before_release:
            loading_index = min(
                frames_before_release,
                key=lambda index: (
                    all_frame_data[index][
                        "average_knee_angle"
                    ]
                ),
            )

        else:
            loading_index = valid_frames[0]

        target_follow_index = (
            release_index
            + round(0.22 * fps)
        )

        follow_index = min(
            valid_frames,
            key=lambda index: abs(
                index
                - target_follow_index
            ),
        )

        release_data = (
            all_frame_data[
                release_index
            ]
        )

        loading_data = (
            all_frame_data[
                loading_index
            ]
        )

        follow_data = (
            all_frame_data[
                follow_index
            ]
        )

        score, strengths, improvements = (
            create_feedback(
                release_elbow_angle=release_data.get(
                    "elbow_angle"
                ),
                release_knee_angle=release_data.get(
                    "average_knee_angle"
                ),
                loading_knee_angle=loading_data.get(
                    "average_knee_angle"
                ),
                release_torso_lean=release_data.get(
                    "torso_lean"
                ),
                wrist_above_eye=release_data.get(
                    "wrist_above_eye",
                    False,
                ),
                follow_through_elbow=follow_data.get(
                    "elbow_angle"
                ),
            )
        )

        progress_bar.progress(
            100,
            text="Analysis complete.",
        )

        st.divider()
        st.header("Your results")

        metric_1, metric_2, metric_3, metric_4 = (
            st.columns(4)
        )

        metric_1.metric(
            "Mechanics screening",
            f"{score}/100",
        )

        metric_2.metric(
            "Estimated release",
            f"{release_data['time']:.2f} sec",
        )

        release_elbow_value = (
            release_data.get(
                "elbow_angle"
            )
        )

        release_knee_value = (
            release_data.get(
                "average_knee_angle"
            )
        )

        metric_3.metric(
            "Release elbow",
            (
                f"{release_elbow_value:.0f}°"
                if release_elbow_value is not None
                else "Not detected"
            ),
        )

        metric_4.metric(
            "Release knees",
            (
                f"{release_knee_value:.0f}°"
                if release_knee_value is not None
                else "Not detected"
            ),
        )

        left_column, right_column = (
            st.columns(
                [1.35, 1]
            )
        )

        with left_column:
            st.subheader(
                "Analyzed video"
            )

            st.video(
                str(output_path)
            )

        with right_column:
            st.subheader(
                "What looks good"
            )

            if strengths:
                for item in strengths:
                    st.success(item)

            else:
                st.info(
                    "Record another clip from a clearer angle "
                    "to identify strengths."
                )

            st.subheader(
                "What to work on"
            )

            for number, item in enumerate(
                improvements,
                start=1,
            ):
                st.warning(
                    f"{number}. {item}"
                )

        st.subheader("Key frames")

        frame_column_1, frame_column_2, frame_column_3 = (
            st.columns(3)
        )

        with frame_column_1:
            st.image(
                cv2.cvtColor(
                    saved_frames[
                        loading_index
                    ],
                    cv2.COLOR_BGR2RGB,
                ),
                caption="Loading position",
                use_container_width=True,
            )

        with frame_column_2:
            st.image(
                cv2.cvtColor(
                    saved_frames[
                        release_index
                    ],
                    cv2.COLOR_BGR2RGB,
                ),
                caption="Estimated release",
                use_container_width=True,
            )

        with frame_column_3:
            st.image(
                cv2.cvtColor(
                    saved_frames[
                        follow_index
                    ],
                    cv2.COLOR_BGR2RGB,
                ),
                caption="Follow-through",
                use_container_width=True,
            )

        st.info(
            "For a more reliable analysis, record at least "
            "five made shots and five missed shots from the same camera position."
        )

        with open(
            output_path,
            "rb",
        ) as analyzed_file:
            st.download_button(
                "Download analyzed video",
                data=analyzed_file.read(),
                file_name="analyzed_jumpshot.mp4",
                mime="video/mp4",
                use_container_width=True,
            )