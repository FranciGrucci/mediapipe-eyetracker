
import dlib
import cv2
import utilities
import numpy as np


class EyeDlib():
    """Class for irises and pupils detection with dlib
    """

    def __init__(self):
        self.hog_face_detector = dlib.get_frontal_face_detector()
        self.dlib_facelandmark = dlib.shape_predictor(
            "shape_predictor_68_face_landmarks.dat")

        return

    def get_eye_region(self, eye_points, face_landmarks, frame):
        """Build a bounding box around the eye from dlib face landmarks

        Args:
            eye_points (List[int]): list containing eye landmark indices
            face_landmarks: Dlib shape predictor output
            frame : Image to process

        Returns:
            (float,float,float,float):returns ( x_min, y_min, x_max, y_max) which are the eye bounding box coordinate
        Example:

            cap = cv2.VideoCapture(0)

            hog_face_detector = dlib.get_frontal_face_detector()
            dlib_facelandmark = dlib.shape_predictor(
                "shape_predictor_68_face_landmarks.dat")

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                faces = hog_face_detector(gray)
                for face in faces:
                    face_landmarks = dlib_facelandmark(gray, face)


                    # Correct eye landmark indices (0-based)
                    left_eye_points = [36, 37, 38, 39, 40, 41]
                    right_eye_points = [42, 43, 44, 45, 46, 47]

                    # Detect iris and pupil in both eyes
                    try:
                        lx1, ly1, lx2, ly2 = self.get_eye_region(
                            left_eye_points, face_landmarks, frame)
                        rx1, ry1, rx2, ry2 = self.get_eye_region(
                        right_eye_points, face_landmarks, frame)
        """
        x_coords = [face_landmarks.part(n).x for n in eye_points]
        y_coords = [face_landmarks.part(n).y for n in eye_points]
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)

        # Add padding to ensure we capture the full eye region
        padding = 5
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(frame.shape[1], x_max + padding)
        y_max = min(frame.shape[0], y_max + padding)

        return x_min, y_min, x_max, y_max

    def draw_iris_and_pupil(self, x_min, y_min, x_max, y_max, frame, iris_circles):
        # Draw iris
        if iris_circles is not None:
            iris_circles = np.uint16(np.around(iris_circles))
            for circle in iris_circles[0, :1]:  # Take the best iris detection
                cx, cy, r = circle

                # Draw iris circle (green)
                cv2.circle(frame, (cx + x_min, cy + y_min), r, (0, 255, 0), 1)
                cv2.circle(frame, (cx + x_min, cy + y_min),
                           r//2, (0, 0, 255), 1)
                # Draw iris center
                cv2.circle(frame, (cx + x_min, cy + y_min),
                           1, (0, 255, 255), -1)

    def detect_iris(self, x_min, y_min, x_max, y_max, gray, frame):
        """Detect the iris inside the eye bounding box using the Hough Transform

        Args:
            x_min (float): Top left eye bounding box x coordinate
            y_min (float): Top left eye bounding box y coordinate
            x_max (float): Bottom right eye bounding box x coordinate
            y_max (float): Bottom right eye bounding box y coordinate
            gray: Gray image to use
            frame: Image to use
        """
        eye = gray[y_min:y_max, x_min:x_max]

        if eye.size == 0:
            return

        eye_processed = eye.copy()

        # Apply histogram equalization for better contrast
        eye_processed = cv2.equalizeHist(eye_processed)

        # Apply Gaussian blur to reduce noise
        eye_processed = cv2.GaussianBlur(eye_processed, (3, 3), 0)

        iris_circles = cv2.HoughCircles(
            eye_processed,
            cv2.HOUGH_GRADIENT,
            dp=1,
            # Minimum distance between circles
            minDist=int(min(eye.shape) * 0.5),
            param1=100,  # Higher threshold for edge detection
            param2=10,   # Accumulator threshold for circle detection
            minRadius=int(min(eye.shape) * 0.3),  # Iris minimum size
            maxRadius=int(min(eye.shape) * 0.7)   # Iris maximum size
        )

        return iris_circles

    def view_from_webcam(self):
        """Use Dlib using webcam image stream
        """
        cap = cv2.VideoCapture(0)

        hog_face_detector = dlib.get_frontal_face_detector()
        dlib_facelandmark = dlib.shape_predictor(
            "shape_predictor_68_face_landmarks.dat")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = hog_face_detector(gray)
            for face in faces:
                face_landmarks = dlib_facelandmark(gray, face)

                # # Draw landmarks
                # for n in range(0, 68):
                #     x = face_landmarks.part(n).x
                #     y = face_landmarks.part(n).y
                #     cv2.circle(frame, (x, y), 1, (0, 255, 255), 1)

                # Correct eye landmark indices (0-based)
                left_eye_points = [36, 37, 38, 39, 40, 41]
                right_eye_points = [42, 43, 44, 45, 46, 47]

                # Detect iris and pupil in both eyes
                try:
                    lx1, ly1, lx2, ly2 = self.get_eye_region(
                        left_eye_points, face_landmarks, frame)
                    rx1, ry1, rx2, ry2 = self.get_eye_region(
                        right_eye_points, face_landmarks, frame)

                    left_iris = self.detect_iris(
                        lx1, ly1, lx2, ly2, gray, frame)
                    self.draw_iris_and_pupil(
                        lx1, ly1, lx2, ly2, frame, left_iris)
                    right_iris = self.detect_iris(
                        rx1, ry1, rx2, ry2, gray, frame)
                    self.draw_iris_and_pupil(
                        rx1, ry1, rx2, ry2, frame, right_iris)

                    # Optional: Draw eye bounding boxes for debugging
                    cv2.rectangle(frame, (lx1, ly1),
                                  (lx2, ly2), (255, 0, 0), 1)
                    cv2.rectangle(frame, (rx1, ry1),
                                  (rx2, ry2), (255, 0, 0), 1)

                except Exception as e:
                    print(f"Error in iris detection: {e}")

            cv2.imshow("Face Landmarks with Iris Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC key
                break

        cap.release()
        cv2.destroyAllWindows()

    def make_iris_yolo_bbox(self, x_min, y_min, x_max, y_max, gray, frame, pupil_scale_factor=2):
        """_summary_

        Args:
            x_min (float): Top left eye bounding box x coordinate
            y_min (float): Top left eye bounding box y coordinate
            x_max (float): Bottom right eye bounding box x coordinate
            y_max (float): Bottom right eye bounding box y coordinate
            gray: Gray image to use
            frame: Image to use
            pupil_scale_factor (int, optional): Parameter for iris bounding box scaling. Used to build pupil bounding box. Defaults to 2.

        Returns:
            Returns (False,False) if no irises are found. (iris_bbox,pupil_bbox) otherwise
        """
        eye = gray[y_min:y_max, x_min:x_max]

        # Check if eye region is valid
        if eye.size == 0:
            return

        # Create a copy for processing
        eye_processed = eye.copy()

        # Apply histogram equalization for better contrast
        eye_processed = cv2.equalizeHist(eye_processed)

        # Apply Gaussian blur to reduce noise
        eye_processed = cv2.GaussianBlur(eye_processed, (3, 3), 0)

        # Detect iris using HoughCircles
        iris_circles = cv2.HoughCircles(
            eye_processed,
            cv2.HOUGH_GRADIENT,
            dp=1,
            # Minimum distance between circles
            minDist=int(min(eye.shape) * 0.5),
            param1=100,  # Higher threshold for edge detection
            param2=10,   # Accumulator threshold for circle detection
            minRadius=int(min(eye.shape) * 0.3),  # Iris minimum size
            maxRadius=int(min(eye.shape) * 0.7)   # Iris maximum size
        )

        # Draw iris
        if iris_circles is not None:
            iris_circles = np.uint16(np.around(iris_circles))
            for circle in iris_circles[0, :1]:  # Take the best iris detection
                cx, cy, r = circle
                # Absolute coordinates on the full frame
                abs_cx = cx + x_min
                abs_cy = cy + y_min
                diameter = 2 * r
                # Normalize to full frame dimensions
                frame_height, frame_width = frame.shape[:2]
                norm_x_center = abs_cx / frame_width
                norm_y_center = abs_cy / frame_height
                norm_width = diameter / frame_width
                norm_height = diameter / frame_height

                # Return as normalized bounding box
                iris_bbox = [norm_x_center, norm_y_center,
                             norm_width, norm_height]
                # Compute scaled-down pupil bounding box
                pupil_width = norm_width / pupil_scale_factor
                pupil_height = norm_height / pupil_scale_factor
                pupil_bbox = [
                    norm_x_center, norm_y_center,
                    pupil_width, pupil_height
                ]
                return iris_bbox, pupil_bbox
        return False, False

    def draw_eye_bboxes(self, image, bboxes):
        """
        Draws left/right iris and pupil bounding boxes on the image.

        Parameters:
            image (np.ndarray): The image to draw on.
            bboxes (list of tuples): [l_iris, l_pupil, r_iris, r_pupil],
                each as (x_center, y_center, width, height) normalized to image size.
        """
        labels = ['L_Iris', 'L_Pupil', 'R_Iris', 'R_Pupil']
        colors = [(0, 255, 0), (0, 0, 255), (0, 255, 0),
                  (0, 0, 255)]  # Green for iris, Red for pupil

        h, w = image.shape[:2]

        for (bbox, label, color) in zip(bboxes, labels, colors):
            if bbox is None:
                continue  # Skip if detection is missing

            x_center, y_center, box_w, box_h = bbox[1:]

            # Convert normalized to absolute pixel coordinates
            x1 = int((x_center - box_w / 2) * w)
            y1 = int((y_center - box_h / 2) * h)
            x2 = int((x_center + box_w / 2) * w)
            y2 = int((y_center + box_h / 2) * h)

            # Draw rectangle
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)

            # Draw label
            cv2.putText(image, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
        cv2.imshow("Face Landmarks with Iris Detection", image)

        key = cv2.waitKey(0)

        cv2.destroyAllWindows()

    def predict(self, sample, output):
        """Build the .txt containing prediction output for a sample

        Args:
            sample : Image to use
            output (str): Destination path fr the .txt
        """

        sample = cv2.imread(sample, cv2.IMREAD_COLOR)

        gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)

        faces = self.hog_face_detector(gray)
        for face in faces:
            face_landmarks = self.dlib_facelandmark(gray, face)

            # # Draw landmarks #Uncomment to see Complete face landmarks
            # for n in range(0, 68):
            #     x = face_landmarks.part(n).x
            #     y = face_landmarks.part(n).y
            #     cv2.circle(sample, (x, y), 1, (0, 255, 255), 1)

            # Correct eye landmark indices (0-based)
            left_eye_points = [36, 37, 38, 39, 40, 41]
            right_eye_points = [42, 43, 44, 45, 46, 47]

            # Detect iris and pupil in both eyes
            # try:
            lx1, ly1, lx2, ly2 = self.get_eye_region(
                left_eye_points, face_landmarks, sample)
            rx1, ry1, rx2, ry2 = self.get_eye_region(
                right_eye_points, face_landmarks, sample)

            left_iris, left_pupil = list(
                self.make_iris_yolo_bbox(lx1, ly1, lx2, ly2, gray, sample))
            if not left_iris or not left_pupil:
                left_iris = [4, 0, 0, 0, 0]
                left_pupil = [4, 0, 0, 0, 0]
            else:
                left_iris.insert(0, 0)
                left_pupil.insert(0, 1)

            right_iris, right_pupil = list(
                self.make_iris_yolo_bbox(rx1, ry1, rx2, ry2, gray, sample))
            if not right_iris or not right_pupil:
                right_iris = [4, 0, 0, 0, 0]
                right_pupil = [4, 0, 0, 0, 0]

            else:

                right_iris.insert(0, 2)
                right_pupil.insert(0, 3)

            full_list = [left_iris, left_pupil, right_iris, right_pupil]
            to_write = []
            for elem in full_list:
                to_write.append(
                    f"{elem[0]} {' '.join([str(round(v, 6)) for v in elem[1:]])}")
            utilities.save_yolo_labels_to_file(to_write, output)
            # self.draw_eye_bboxes(sample,[left_iris,left_pupil,right_iris,right_pupil]) #Uncomment for debug purposes
    # def process_video(self, input_video_path, output_video_path=None, show_preview=True, save_labels=False, labels_dir=None):
    #     """Process a video file to detect iris and pupil in each frame

    #     Args:
    #         input_video_path (str): Path to the input video file
    #         output_video_path (str, optional): Path to save the output video with annotations. Defaults to None.
    #         show_preview (bool, optional): Whether to display the video during processing. Defaults to True.
    #         save_labels (bool, optional): Whether to save YOLO format labels for each frame. Defaults to False.
    #         labels_dir (str, optional): Directory to save label files when save_labels is True. Defaults to None.

    #     Returns:
    #         bool: True if processing completed successfully, False otherwise

    #     Example:
    #         eye_detector = EyeDlib()

    #         # Process video with preview only
    #         eye_detector.process_video("input_video.mp4")

    #         # Process and save annotated video
    #         eye_detector.process_video("input_video.mp4", "output_video.mp4")

    #         # Process and save both video and labels
    #         eye_detector.process_video("input_video.mp4", "output_video.mp4",
    #                                 save_labels=True, labels_dir="labels/")
    #     """
    #     import os

    #     # Check if input video exists
    #     if not os.path.exists(input_video_path):
    #         print(f"Error: Input video file '{input_video_path}' not found.")
    #         return False

    #     # Open input video
    #     cap = cv2.VideoCapture(input_video_path)
    #     if not cap.isOpened():
    #         print(f"Error: Could not open video file '{input_video_path}'.")
    #         return False

    #     # Get video properties
    #     fps = int(cap.get(cv2.CAP_PROP_FPS))
    #     width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    #     height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    #     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    #     print(f"Processing video: {input_video_path}")
    #     print(f"Resolution: {width}x{height}, FPS: {fps}, Total frames: {total_frames}")

    #     # Setup video writer if output path is provided
    #     out = None
    #     if output_video_path:
    #         fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    #         out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    #         if not out.isOpened():
    #             print(f"Error: Could not create output video file '{output_video_path}'.")
    #             cap.release()
    #             return False

    #     # Create labels directory if needed
    #     if save_labels and labels_dir:
    #         os.makedirs(labels_dir, exist_ok=True)

    #     frame_count = 0
    #     successful_detections = 0

    #     # FPS counter variables
    #     fps_counter = 0
    #     fps_start_time = cv2.getTickCount()
    #     current_fps = 0

    #     try:
    #         while True:
    #             ret, frame = cap.read()
    #             if not ret:
    #                 break

    #             frame_count += 1
    #             fps_counter += 1

    #             # Calculate FPS every 30 frames
    #             if fps_counter >= 30:
    #                 fps_end_time = cv2.getTickCount()
    #                 time_elapsed = (fps_end_time - fps_start_time) / cv2.getTickFrequency()
    #                 current_fps = fps_counter / time_elapsed
    #                 fps_counter = 0
    #                 fps_start_time = cv2.getTickCount()

    #             # Convert to grayscale for processing
    #             gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    #             # Detect faces
    #             faces = self.hog_face_detector(gray)

    #             # Process each face (usually just one)
    #             for face in faces:
    #                 face_landmarks = self.dlib_facelandmark(gray, face)

    #                 # Eye landmark indices
    #                 left_eye_points = [36, 37, 38, 39, 40, 41]
    #                 right_eye_points = [42, 43, 44, 45, 46, 47]

    #                 try:
    #                     # Get eye regions
    #                     lx1, ly1, lx2, ly2 = self.get_eye_region(
    #                         left_eye_points, face_landmarks, frame)
    #                     rx1, ry1, rx2, ry2 = self.get_eye_region(
    #                         right_eye_points, face_landmarks, frame)

    #                     # Detect iris and pupil in both eyes
    #                     left_iris = self.detect_iris(lx1, ly1, lx2, ly2, gray, frame)
    #                     right_iris = self.detect_iris(rx1, ry1, rx2, ry2, gray, frame)

    #                     # Draw annotations on frame
    #                     self.draw_iris_and_pupil(lx1, ly1, lx2, ly2, frame, left_iris)
    #                     self.draw_iris_and_pupil(rx1, ry1, rx2, ry2, frame, right_iris)

    #                     # # Optional: Draw eye bounding boxes
    #                     # cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (255, 0, 0), 1)
    #                     # cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 0, 0), 1)

    #                     # Save labels if requested
    #                     if save_labels and labels_dir:
    #                         left_iris_bbox, left_pupil_bbox = self.make_iris_yolo_bbox(
    #                             lx1, ly1, lx2, ly2, gray, frame)
    #                         right_iris_bbox, right_pupil_bbox = self.make_iris_yolo_bbox(
    #                             rx1, ry1, rx2, ry2, gray, frame)

    #                         # Prepare YOLO format labels
    #                         labels = []

    #                         # Left eye
    #                         if left_iris_bbox and left_pupil_bbox:
    #                             left_iris_label = [0] + list(left_iris_bbox)
    #                             left_pupil_label = [1] + list(left_pupil_bbox)
    #                             labels.extend([left_iris_label, left_pupil_label])
    #                         else:
    #                             labels.extend([[4, 0, 0, 0, 0], [4, 0, 0, 0, 0]])

    #                         # Right eye
    #                         if right_iris_bbox and right_pupil_bbox:
    #                             right_iris_label = [2] + list(right_iris_bbox)
    #                             right_pupil_label = [3] + list(right_pupil_bbox)
    #                             labels.extend([right_iris_label, right_pupil_label])
    #                         else:
    #                             labels.extend([[4, 0, 0, 0, 0], [4, 0, 0, 0, 0]])

    #                         # Save labels to file
    #                         label_filename = f"frame_{frame_count:06d}.txt"
    #                         label_path = os.path.join(labels_dir, label_filename)
    #                         to_write = []
    #                         for label in labels:
    #                             to_write.append(
    #                                 f"{label[0]} {' '.join([str(round(v, 6)) for v in label[1:]])}")
    #                         utilities.save_yolo_labels_to_file(to_write, label_path)

    #                     successful_detections += 1

    #                 except Exception as e:
    #                     print(f"Error processing frame {frame_count}: {e}")

    #             # Add frame counter and FPS to the image
    #             # Add processing info to frame
    #             progress = (frame_count / total_frames) * 100 if total_frames > 0 else 0

    #             cv2.putText(frame, f'Frame: {frame_count}/{total_frames} ({progress:.1f}%)',
    #                     (10, height - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    #             cv2.putText(frame, f'Avg FPS: {current_fps:.2f}',
    #                     (10, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    #             # Show preview if requested
    #             if show_preview:
    #                 cv2.imshow("Video Processing - Iris Detection", frame)
    #                 key = cv2.waitKey(1) & 0xFF
    #                 if key == 27:  # ESC key to stop
    #                     print("Processing stopped by user.")
    #                     break
    #                 elif key == ord(' '):  # Space to pause
    #                     print("Paused. Press any key to continue...")
    #                     cv2.waitKey(0)

    #             # Write frame to output video
    #             if out:
    #                 out.write(frame)

    #             # Print progress every 30 frames
    #             if frame_count % 30 == 0:
    #                 progress = (frame_count / total_frames) * 100
    #                 print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")

    #     except KeyboardInterrupt:
    #         print("\nProcessing interrupted by user.")

    #     finally:
    #         # Clean up
    #         cap.release()
    #         if out:
    #             out.release()
    #         if show_preview:
    #             cv2.destroyAllWindows()

    #     # Print summary
    #     print(f"\nProcessing completed!")
    #     print(f"Total frames processed: {frame_count}")
    #     print(f"Successful detections: {successful_detections}")
    #     print(f"Detection rate: {(successful_detections/frame_count)*100:.1f}%")
    #     print(f"Average processing FPS: {current_fps:.1f}")

    #     if output_video_path:
    #         print(f"Annotated video saved to: {output_video_path}")

    #     if save_labels and labels_dir:
    #         print(f"Labels saved to directory: {labels_dir}")

    #     return True

    def process_video(self, input_video_path, output_video_path=None, show_preview=True, save_labels=False, labels_dir=None):
        """Process a video file to detect iris and pupil in each frame

        Args:
            input_video_path (str): Path to the input video file
            output_video_path (str, optional): Path to save the output video with annotations. Defaults to None.
            show_preview (bool, optional): Whether to display the video during processing. Defaults to True.
            save_labels (bool, optional): Whether to save YOLO format labels for each frame. Defaults to False.
            labels_dir (str, optional): Directory to save label files when save_labels is True. Defaults to None.

        Returns:
            bool: True if processing completed successfully, False otherwise

        Example:
            eye_detector = EyeDlib()

            # Process video with preview only
            eye_detector.process_video("input_video.mp4")

            # Process and save annotated video
            eye_detector.process_video("input_video.mp4", "output_video.mp4")

            # Process and save both video and labels
            eye_detector.process_video("input_video.mp4", "output_video.mp4", 
                                    save_labels=True, labels_dir="labels/")
        """
        import os

        # Check if input video exists
        if not os.path.exists(input_video_path):
            print(f"Error: Input video file '{input_video_path}' not found.")
            return False

        # Open input video
        cap = cv2.VideoCapture(input_video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video file '{input_video_path}'.")
            return False

        # Get video properties with better FPS handling
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Validate and handle FPS
        if not fps or fps <= 0:
            print("Warning: Invalid FPS detected, defaulting to 30 FPS")
            fps = 30.0

        duration = total_frames / fps if total_frames > 0 else 0

        print(f"Processing video: {input_video_path}")
        print(f"Video properties:")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps:.2f}")
        print(f"  Total frames: {total_frames}")
        print(f"  Duration: {duration:.2f} seconds")

        # Setup video writer if output path is provided
        out = None
        if output_video_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(
                output_video_path, fourcc, fps, (width, height))
            if not out.isOpened():
                print(
                    f"Error: Could not create output video file '{output_video_path}'.")
                cap.release()
                return False

        # Create labels directory if needed
        if save_labels and labels_dir:
            os.makedirs(labels_dir, exist_ok=True)

        frame_count = 0
        successful_detections = 0

        # FPS calculation variables (matching DualYolo implementation)
        start_time = cv2.getTickCount()
        last_progress_time = start_time
        current_fps = 0.0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # Convert to grayscale for processing
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # Detect faces
                faces = self.hog_face_detector(gray)

                # Process each face (usually just one)
                for face in faces:
                    face_landmarks = self.dlib_facelandmark(gray, face)

                    # Eye landmark indices
                    left_eye_points = [36, 37, 38, 39, 40, 41]
                    right_eye_points = [42, 43, 44, 45, 46, 47]

                    try:
                        # Get eye regions
                        lx1, ly1, lx2, ly2 = self.get_eye_region(
                            left_eye_points, face_landmarks, frame)
                        rx1, ry1, rx2, ry2 = self.get_eye_region(
                            right_eye_points, face_landmarks, frame)

                        # Detect iris and pupil in both eyes
                        left_iris = self.detect_iris(
                            lx1, ly1, lx2, ly2, gray, frame)
                        right_iris = self.detect_iris(
                            rx1, ry1, rx2, ry2, gray, frame)

                        # Draw annotations on frame
                        self.draw_iris_and_pupil(
                            lx1, ly1, lx2, ly2, frame, left_iris)
                        self.draw_iris_and_pupil(
                            rx1, ry1, rx2, ry2, frame, right_iris)

                        # # Optional: Draw eye bounding boxes
                        # cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (255, 0, 0), 1)
                        # cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 0, 0), 1)

                        # Save labels if requested
                        if save_labels and labels_dir:
                            left_iris_bbox, left_pupil_bbox = self.make_iris_yolo_bbox(
                                lx1, ly1, lx2, ly2, gray, frame)
                            right_iris_bbox, right_pupil_bbox = self.make_iris_yolo_bbox(
                                rx1, ry1, rx2, ry2, gray, frame)

                            # Prepare YOLO format labels
                            labels = []

                            # Left eye
                            if left_iris_bbox and left_pupil_bbox:
                                left_iris_label = [0] + list(left_iris_bbox)
                                left_pupil_label = [1] + list(left_pupil_bbox)
                                labels.extend(
                                    [left_iris_label, left_pupil_label])
                            else:
                                labels.extend(
                                    [[4, 0, 0, 0, 0], [4, 0, 0, 0, 0]])

                            # Right eye
                            if right_iris_bbox and right_pupil_bbox:
                                right_iris_label = [2] + list(right_iris_bbox)
                                right_pupil_label = [3] + \
                                    list(right_pupil_bbox)
                                labels.extend(
                                    [right_iris_label, right_pupil_label])
                            else:
                                labels.extend(
                                    [[4, 0, 0, 0, 0], [4, 0, 0, 0, 0]])

                            # Save labels to file
                            label_filename = f"frame_{frame_count:06d}.txt"
                            label_path = os.path.join(
                                labels_dir, label_filename)
                            to_write = []
                            for label in labels:
                                to_write.append(
                                    f"{label[0]} {' '.join([str(round(v, 6)) for v in label[1:]])}")
                            utilities.save_yolo_labels_to_file(
                                to_write, label_path)

                        successful_detections += 1

                    except Exception as e:
                        print(f"Error processing frame {frame_count}: {e}")

                # Calculate and display FPS (matching DualYolo implementation)
                current_time = cv2.getTickCount()
                elapsed_time = (current_time - start_time) / \
                    cv2.getTickFrequency()
                processing_fps = frame_count / elapsed_time if elapsed_time > 0 else 0

                # Calculate instantaneous FPS (over last second)
                time_since_last_progress = (
                    current_time - last_progress_time) / cv2.getTickFrequency()

                # Add processing info to frame
                progress = (frame_count / total_frames) * \
                    100 if total_frames > 0 else 0

                cv2.putText(frame, f'Frame: {frame_count}/{total_frames} ({progress:.1f}%)',
                            (10, height - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, f'Avg FPS: {processing_fps:.2f}',
                            (10, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # Show preview if requested
                if show_preview:
                    cv2.imshow("Video Processing - Iris Detection", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27:  # ESC key to stop
                        print("Processing stopped by user.")
                        break
                    elif key == ord('p'):  # P key to pause
                        print("Paused. Press any key to continue...")
                        pause_start = cv2.getTickCount()
                        cv2.waitKey(0)
                        pause_end = cv2.getTickCount()
                        # Adjust start_time to account for pause duration
                        pause_duration = pause_end - pause_start
                        start_time += pause_duration

                # Write frame to output video
                if out:
                    out.write(frame)

                # Print progress every 100 frames or every 2 seconds, whichever comes first
                if (frame_count % 100 == 0) or (time_since_last_progress >= 2.0):
                    # Calculate ETA
                    if processing_fps > 0:
                        remaining_frames = total_frames - frame_count
                        eta_seconds = remaining_frames / processing_fps
                        eta_minutes = eta_seconds / 60

                        if eta_minutes > 1:
                            eta_str = f"ETA: {eta_minutes:.1f} min"
                        else:
                            eta_str = f"ETA: {eta_seconds:.0f} sec"
                    else:
                        eta_str = "ETA: calculating..."

                    print(f"Processed {frame_count}/{total_frames} frames ({progress:.1f}%) - "
                          f"Avg FPS: {processing_fps:.2f} - {eta_str}")
                    last_progress_time = current_time

        except KeyboardInterrupt:
            print("\nProcessing interrupted by user.")

        except Exception as e:
            print(f"Error during processing: {str(e)}")

        finally:
            # Clean up
            cap.release()
            if out:
                out.release()
            if show_preview:
                cv2.destroyAllWindows()

            # Final statistics with better precision
            end_time = cv2.getTickCount()
            total_time = (end_time - start_time) / cv2.getTickFrequency()
            avg_fps = frame_count / total_time if total_time > 0 else 0

            # Calculate processing speed relative to real-time
            realtime_duration = frame_count / fps if fps > 0 else 0
            speed_factor = realtime_duration / total_time if total_time > 0 else 0

            print(f"\nProcessing completed!")
            print(f"Total frames processed: {frame_count}")
            print(f"Successful detections: {successful_detections}")
            print(
                f"Detection rate: {(successful_detections/frame_count)*100:.1f}%")
            print(
                f"Processed {frame_count} frames in {total_time:.2f} seconds")
            print(f"Average processing FPS: {avg_fps:.2f}")
            print(f"Processing speed: {speed_factor:.2f}x real-time")

            if output_video_path:
                print(f"Annotated video saved to: {output_video_path}")

            if save_labels and labels_dir:
                print(f"Labels saved to directory: {labels_dir}")

        return True
