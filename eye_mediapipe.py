import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2
from const import MODEL_PATH, PUPIL_SCALE_FACTOR
import numpy as np
from mediapipe.framework.formats import landmark_pb2

import os
import tqdm

from utilities import save_yolo_labels_to_file, generate_yolo_labels


class EyeMediaPipe:
    def __init__(self, model_path):
        self.base_options = python.BaseOptions(model_asset_path=model_path)
        self.options = vision.FaceLandmarkerOptions(base_options=self.base_options,
                                                    output_face_blendshapes=True,
                                                    output_facial_transformation_matrixes=True,
                                                    num_faces=1)
        self.detector = vision.FaceLandmarker.create_from_options(self.options)

    def get_pupils_landmark_from_iris(self, left_iris_landmark, left_iris_center, right_iris_landmark, right_iris_center, pupil_scale_factor):
        """Auxilirary function that generates pupils landmarks for both eyes scaling iris landmarks of a factor equal to pupil_scale_factor

        Args:
            left_iris_landmark (List[tuple(int,int)]): List of 4 tuples containing left iris landmarks coordinates i.e. [(x1,y1),...,(x4,y4)]
            left_iris_center (tuple(int,int)): Tuple containing left iris center i.e. (x,y)
            right_iris_landmark (List[tuple(int,int)]): List of 4 tuples containing right iris landmarks coordinates i.e. [(x1,y1),...,(x4,y4)]
            right_iris_center (tuple(int,int)): Tuple containing right iris center i.e. (x,y)
            pupil_scale_factor (int): Iris landmarks scale factor

        Returns:
            left_pupil_landmark,right_pupil_landmark: return a tuple containing the list of left and right pupil landmarks as List[tuple(int,int)], i.e. ([(x1,y1),...,(x4,y4), [(x1,y1),...,(x4,y4)])
        """
        left_pupil_landmark = []
        x = left_iris_center[0]
        y = left_iris_center[1]

        for landmark in left_iris_landmark:
            left_pupil_x = x + (landmark[0] - x) / pupil_scale_factor
            left_pupil_y = y + (landmark[1] - y) / pupil_scale_factor
            left_pupil_landmark.append((int(left_pupil_x), int(left_pupil_y)))

        right_pupil_landmark = []
        x = right_iris_center[0]
        y = right_iris_center[1]

        for landmark in right_iris_landmark:
            right_pupil_x = x + (landmark[0] - x) / pupil_scale_factor
            right_pupil_y = y + (landmark[1] - y) / pupil_scale_factor
            right_pupil_landmark.append(
                (int(right_pupil_x), int(right_pupil_y)))

        return left_pupil_landmark, right_pupil_landmark

    def get_eye_landmarks(self, rgb_image, detection_result, pupil_scale_factor):
        """Returns eye landmarks from input image

        Args:
            rgb_image (numpy Array): Input image as image.numpy_view()
            detection_result: Detection result obtained as detection_result = detector.detect(image) from mediapipe

            pupil_scale_factor (int): Iris landmarks scale factor

        Returns:
            dict: Dictionary containing all landmarks information structured as: {"left_iris_landmarks":[],"left_iris_center":(),"left_pupil_landmarks":[],"right_iris_landmarks":[],"right_iris_center":(),"right_pupil_landmarks":[]}
            where:
                left_iris_landmark (List[tuple(int,int)]): List of 4 tuples containing left iris landmarks coordinates i.e. [(x1,y1),...,(x4,y4)]
                left_iris_center (tuple(int,int)): Tuple containing left iris center i.e. (x,y)
                right_iris_landmark (List[tuple(int,int)]): List of 4 tuples containing right iris landmarks coordinates i.e. [(x1,y1),...,(x4,y4)]
                right_iris_center (tuple(int,int)): Tuple containing right iris center i.e. (x,y)
                left_pupil_landmark (List[tuple(int,int)]): List of 4 tuples containing left pupil landmarks coordinates i.e. [(x1,y1),...,(x4,y4)] (obtained as left_iris_landmarks/pupil_scale_factor)
                right_iris_landmark (List[tuple(int,int)]): List of 4 tuples containing right pupil landmarks coordinates i.e. [(x1,y1),...,(x4,y4)] (obtained as right_iris_landmarks/pupil_scale_factor)
            Example:
                eye_landmark = utilities.get_eye_landmarks(image.numpy_view(), detection_result, PUPIL_SCALE_FACTOR)
                annotated_image = eye_landmark_test(image.numpy_view(), eye_landmark)
                utilities.show_image(annotated_image,"Image",True)
        """
        face_landmarks_list = detection_result.face_landmarks
        annotated_image = np.copy(rgb_image)

        for idx in range(len(face_landmarks_list)):
            face_landmarks = face_landmarks_list[idx]

            face_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
            face_landmarks_proto.landmark.extend([
                landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in face_landmarks
            ])

            # Define iris landmark indices
            # Left iris: 468-477 (5 points around iris + center)
            # Right iris: 473-477 (5 points around iris + center)
            left_iris = [469, 470, 471, 472]    # Left iris boundary points
            right_iris = [474, 475, 476, 477]   # Right iris boundary points
            left_iris_center = 468               # Left iris center
            right_iris_center = 473             # Right iris center

            # Combine all iris points
            iris_landmarks = left_iris + right_iris + \
                [left_iris_center, right_iris_center]
            iris_centers = [left_iris_center, right_iris_center]
            res = {"left_iris_landmarks": [], "left_iris_center": (), "left_pupil_landmarks": [
            ], "right_iris_landmarks": [], "right_iris_center": (), "right_pupil_landmarks": []}

            for i, landmark in enumerate(face_landmarks):
                if i in iris_landmarks:
                    x = int(landmark.x * annotated_image.shape[1])
                    y = int(landmark.y * annotated_image.shape[0])
                    if i in left_iris:
                        res["left_iris_landmarks"].append((x, y))

                    elif i in right_iris:
                        res["right_iris_landmarks"].append((x, y))

                    elif i in iris_centers:
                        if i == left_iris_center:
                            res["left_iris_center"] = (x, y)
                        else:
                            res["right_iris_center"] = (x, y)
            if res["left_iris_landmarks"] and res["left_iris_center"] and res["right_iris_landmarks"] and res["right_iris_center"]:

                res["left_pupil_landmarks"], res["right_pupil_landmarks"] = self.get_pupils_landmark_from_iris(
                    res["left_iris_landmarks"], res["left_iris_center"], res["right_iris_landmarks"], res["right_iris_center"], pupil_scale_factor)

                return res
            else:
                return False

    def draw_eye_landmarks_on_frame(self, frame, eye_landmark_dict):
        """Draw eye landmarks and bounding circles on a frame

        Args:
            frame (numpy.ndarray): Input frame (BGR format)
            eye_landmark_dict (dict): Dictionary containing eye landmarks

        Returns:
            numpy.ndarray: Annotated frame
        """
        import cv2

        if not eye_landmark_dict:
            return frame

        annotated_frame = frame.copy()

        # Colors for different elements (BGR format)
        colors = {
            'left_iris': (0, 255, 0),      # Blue
            'right_iris': (0, 255, 0),     # Green
            'left_pupil': (0, 0, 255),     # Red
            'right_pupil': (255, 0, 255),  # Magenta
            'centers': (0, 255, 255)       # Yellow
        }

        # Draw iris landmarks and bounding circles
        if eye_landmark_dict.get('left_iris_landmarks'):
            points = eye_landmark_dict['left_iris_landmarks']
            # Draw landmarks
            # for point in points:
            #     cv2.circle(annotated_frame, point, 1, colors['left_iris'], -1)
            # Draw bounding circle
            x_coords = [p[0] for p in points]
            y_coords = [p[1] for p in points]
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)

            # Calculate circle from bounding box
            center_x = (x_min + x_max) // 2
            center_y = (y_min + y_max) // 2
            radius = max(x_max - x_min, y_max - y_min) // 2

            cv2.circle(annotated_frame, (center_x, center_y),
                       radius, colors['left_iris'], 1)
            # cv2.putText(annotated_frame, 'L_IRIS', (center_x, center_y-radius-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors['left_iris'], 1)

        if eye_landmark_dict.get('right_iris_landmarks'):
            points = eye_landmark_dict['right_iris_landmarks']
            # Draw landmarks
            # for point in points:
            #     cv2.circle(annotated_frame, point, 2, colors['right_iris'], -1)
            # Draw bounding circle
            x_coords = [p[0] for p in points]
            y_coords = [p[1] for p in points]
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)

            # Calculate circle from bounding box
            center_x = (x_min + x_max) // 2
            center_y = (y_min + y_max) // 2
            radius = max(x_max - x_min, y_max - y_min) // 2

            cv2.circle(annotated_frame, (center_x, center_y),
                       radius, colors['right_iris'], 1)
            # cv2.putText(annotated_frame, 'R_IRIS', (center_x, center_y-radius-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors['right_iris'], 1)

        # Draw pupil landmarks and bounding circles
        if eye_landmark_dict.get('left_pupil_landmarks'):
            points = eye_landmark_dict['left_pupil_landmarks']
            # Draw landmarks
            # for point in points:
            #     cv2.circle(annotated_frame, point, 1, colors['left_pupil'], -1)
            # Draw bounding circle
            x_coords = [p[0] for p in points]
            y_coords = [p[1] for p in points]
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)

            # Calculate circle from bounding box
            center_x = (x_min + x_max) // 2
            center_y = (y_min + y_max) // 2
            radius = max(x_max - x_min, y_max - y_min) // 2

            cv2.circle(annotated_frame, (center_x, center_y),
                       radius, colors['left_pupil'], 1)
            # cv2.putText(annotated_frame, 'L_PUPIL', (center_x, center_y-radius-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors['left_pupil'], 1)

        if eye_landmark_dict.get('right_pupil_landmarks'):
            points = eye_landmark_dict['right_pupil_landmarks']
            # Draw landmarks
            # for point in points:
            #     cv2.circle(annotated_frame, point,1, colors['right_pupil'], -1)
            # Draw bounding circle
            x_coords = [p[0] for p in points]
            y_coords = [p[1] for p in points]
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)

            # Calculate circle from bounding box
            center_x = (x_min + x_max) // 2
            center_y = (y_min + y_max) // 2
            radius = max(x_max - x_min, y_max - y_min) // 2

            cv2.circle(annotated_frame, (center_x, center_y),
                       radius, colors['right_pupil'], 1)
            # cv2.putText(annotated_frame, 'R_PUPIL', (center_x, center_y-radius-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors['right_pupil'], 1)

        # Draw iris centers
        if eye_landmark_dict.get('left_iris_center'):
            center = eye_landmark_dict['left_iris_center']
            cv2.circle(annotated_frame, center, 1, colors['centers'], -1)
            # cv2.putText(annotated_frame, 'L_CENTER', (center[0]+5, center[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colors['centers'], 1)

        if eye_landmark_dict.get('right_iris_center'):
            center = eye_landmark_dict['right_iris_center']
            cv2.circle(annotated_frame, center, 1, colors['centers'], -1)
            # cv2.putText(annotated_frame, 'R_CENTER', (center[0]+5, center[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colors['centers'], 1)

        return annotated_frame

    def view_from_webcam(self):
        """
        Visualize live webcam with MediaPipe eye detection and labeling.

        Controls:
            - Press 'q' to quit
        """

        # Open webcam (use 0 for default camera)
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam.")

        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        print(
            f"Webcam resolution: {frame_width}x{frame_height}, FPS: {fps:.2f}")

        paused = False
        frame_count = 0
        detection_count = 0
        detection_times = []

        # FPS monitoring
        start_time = cv2.getTickCount()
        fps_counter = 0
        fps_timer = cv2.getTickCount()
        instantaneous_fps = 0.0

        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("Webcam read failed.")
                    break

                frame_count += 1
                current_frame = frame.copy()

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                # Detection timing
                detection_start = cv2.getTickCount()
                try:
                    detection_result = self.detector.detect(mp_image)
                    eye_landmark = self.get_eye_landmarks(
                        rgb_frame, detection_result, PUPIL_SCALE_FACTOR)
                    if eye_landmark:
                        current_frame = self.draw_eye_landmarks_on_frame(
                            current_frame, eye_landmark)
                        detection_count += 1
                except Exception as e:
                    cv2.putText(current_frame, f"ERROR: {str(e)[:50]}", (
                        10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                detection_end = cv2.getTickCount()
                detection_time = (
                    detection_end - detection_start) / cv2.getTickFrequency()
                detection_times.append(detection_time)
                if len(detection_times) > 100:
                    detection_times.pop(0)

                # Calculate FPS
                elapsed_time = (cv2.getTickCount() -
                                start_time) / cv2.getTickFrequency()
                avg_fps = frame_count / elapsed_time if elapsed_time > 0 else 0

                fps_counter += 1
                if fps_counter >= 30:
                    now = cv2.getTickCount()
                    dt = (now - fps_timer) / cv2.getTickFrequency()
                    instantaneous_fps = 30 / dt if dt > 0 else 0
                    fps_timer = now
                    fps_counter = 0

            # Show frame
            cv2.imshow("MediaPipe", current_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

        # Cleanup
        cap.release()
        cv2.destroyAllWindows()

    def process_video(self, input_video_path, output_video_path=None,
                      show_preview=False, save_txt=False, txt_output_dir=None,save_output = True):
        """
        Automatically label a video by detecting eyes with MediaPipe and creating YOLO-format bounding boxes,
        with optional preview and video recording.

        Args:
            video_path (str): Input video path
            output_labels_path (str): Directory to save YOLO label files
            preview (bool): Show real-time preview with eye landmarks
            save_output (bool): Save live-annotated video
            output_video_path (str): Optional custom path for output video
            window_name (str): Display window title if preview is enabled

        Returns:
            dict: Summary statistics
        """

        os.makedirs(txt_output_dir, exist_ok=True)

        cap = cv2.VideoCapture(input_video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {input_video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if not fps or fps <= 0:
            print("Warning: Invalid FPS detected, defaulting to 30 FPS")
            fps = 30.0

        print(f"Processing video: {input_video_path}")
        print(
            f"Resolution: {frame_width}x{frame_height}, FPS: {fps:.2f}, Total Frames: {total_frames}")

        successful_detections = 0
        failed_detections = 0
        frame_count = 0

        # Start time for average FPS
        start_time = cv2.getTickCount()
        last_progress_time = start_time

        # Video writer setup
        video_writer = None
        if save_output:
            if output_video_path is None:
                base_name = os.path.splitext(os.path.basename(input_video_path))[0]
                output_video_path = f"{base_name}_labeled.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(
                output_video_path, fourcc, fps, (frame_width, frame_height))
            if not video_writer.isOpened():
                print(f"Warning: Could not write to {output_video_path}")
                save_output = False

        with tqdm.tqdm(total=total_frames, desc="Processing frames") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                try:
                    detection_result = self.detector.detect(mp_image)
                    eye_landmark = self.get_eye_landmarks(
                        rgb_frame, detection_result, PUPIL_SCALE_FACTOR)

                    if eye_landmark:
                        yolo_labels = generate_yolo_labels(
                            eye_landmark, rgb_frame.shape, False)
                        if save_txt:
                            label_filename = f"frame_{frame_count:06d}.txt"
                            label_path = os.path.join(
                                txt_output_dir, label_filename)
                            save_yolo_labels_to_file(yolo_labels, label_path)

                        annotated_frame = self.draw_eye_landmarks_on_frame(
                            frame, eye_landmark)

                        

                        
                        # Overlay progress and FPS on frame
                        current_time = cv2.getTickCount()
                        elapsed_time = (
                            current_time - start_time) / cv2.getTickFrequency()
                        avg_fps = frame_count / elapsed_time if elapsed_time > 0 else 0
                        percent_complete = (
                            frame_count / total_frames) * 100 if total_frames > 0 else 0

                        cv2.putText(annotated_frame, f"Frame: {frame_count}/{total_frames} ({percent_complete:.1f}%)",
                                    (10, frame_height - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        cv2.putText(annotated_frame, f"Avg FPS: {avg_fps:.2f}",
                                    (10, frame_height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        if save_output and video_writer:
                            video_writer.write(annotated_frame)
                        if show_preview:
                            cv2.imshow('Video Processing Preview', annotated_frame)
                            key = cv2.waitKey(1) & 0xFF
                            if key == ord('q'):
                                print("Preview interrupted by user.")
                                break
                                        
                        successful_detections += 1
                    else:
                        failed_detections += 1

                except Exception as e:
                    print(f"Error on frame {frame_count}: {e}")
                    failed_detections += 1

                frame_count += 1
                pbar.update(1)

                # Log progress every 100 frames or 2 seconds
                current_tick = cv2.getTickCount()
                time_since_last = (
                    current_tick - last_progress_time) / cv2.getTickFrequency()
                if frame_count % 100 == 0 or time_since_last >= 2.0:
                    elapsed = (current_tick - start_time) / \
                        cv2.getTickFrequency()
                    avg_fps = frame_count / elapsed if elapsed > 0 else 0
                    # print(f"Processed {frame_count}/{total_frames} frames — Avg FPS: {avg_fps:.2f}")
                    last_progress_time = current_tick

        # Cleanup
        cap.release()
        if video_writer:
            video_writer.release()
            print(f"Annotated video saved to: {output_video_path}")
        if show_preview:
            cv2.destroyAllWindows()

        # Final stats
        end_time = cv2.getTickCount()
        total_time = (end_time - start_time) / cv2.getTickFrequency()
        avg_fps = frame_count / total_time if total_time > 0 else 0
        success_rate = (successful_detections / frame_count *
                        100) if frame_count > 0 else 0

        print(f"\nLabeling complete")
        print(
            f"Total: {frame_count}, Success: {successful_detections}, Fail: {failed_detections}")
        print(f"Average processing FPS: {avg_fps:.2f}")
        print(f"Success rate: {success_rate:.2f}%")

        return {
            'total_frames': frame_count,
            'successful_detections': successful_detections,
            'failed_detections': failed_detections,
            'success_rate': success_rate,
            'avg_fps': avg_fps,
            'processing_time': total_time,
            'output_video_path': output_video_path if save_output else None
        }
