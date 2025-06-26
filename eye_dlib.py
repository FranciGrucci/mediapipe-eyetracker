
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
                # Draw iris circle (green)
                cv2.circle(frame, (cx + x_min, cy + y_min), r, (0, 255, 0), 2)
                # Draw iris center
                cv2.circle(frame, (cx + x_min, cy + y_min), 2, (0, 255, 0), -1)

                # Add text label
                cv2.putText(frame, 'Iris', (cx + x_min - 10, cy + y_min - r - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)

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

                # Draw landmarks
                for n in range(0, 68):
                    x = face_landmarks.part(n).x
                    y = face_landmarks.part(n).y
                    cv2.circle(frame, (x, y), 1, (0, 255, 255), 1)

                # Correct eye landmark indices (0-based)
                left_eye_points = [36, 37, 38, 39, 40, 41]
                right_eye_points = [42, 43, 44, 45, 46, 47]

                # Detect iris and pupil in both eyes
                try:
                    lx1, ly1, lx2, ly2 = self.get_eye_region(
                        left_eye_points, face_landmarks, frame)
                    rx1, ry1, rx2, ry2 = self.get_eye_region(
                        right_eye_points, face_landmarks, frame)

                    self.detect_iris(lx1, ly1, lx2, ly2, gray, frame)
                    self.detect_iris(rx1, ry1, rx2, ry2, gray, frame)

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

    def make_iris_bbox(self, x_min, y_min, x_max, y_max, gray, frame, pupil_scale_factor=2):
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
                # # Draw iris bounding box (blue)
                # box_x1 = int((norm_x_center - norm_width / 2) * frame_width)
                # box_y1 = int((norm_y_center - norm_height / 2) * frame_height)
                # box_x2 = int((norm_x_center + norm_width / 2) * frame_width)
                # box_y2 = int((norm_y_center + norm_height / 2) * frame_height)
                # cv2.rectangle(frame, (box_x1, box_y1), (box_x2, box_y2), (255, 0, 0), 1)
                # cv2.putText(frame, 'BBox', (box_x1, box_y1 - 5),
                #     cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)
                # # Draw pupil bounding box (red)
                # pupil_x1 = int((norm_x_center - pupil_width / 2) * frame_width)
                # pupil_y1 = int((norm_y_center - pupil_height / 2) * frame_height)
                # pupil_x2 = int((norm_x_center + pupil_width / 2) * frame_width)
                # pupil_y2 = int((norm_y_center + pupil_height / 2) * frame_height)
                # cv2.rectangle(frame, (pupil_x1, pupil_y1), (pupil_x2, pupil_y2), (0, 0, 255), 1)
                # cv2.putText(frame, 'Pupil', (pupil_x1, pupil_y1 - 5),
                #             cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)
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

            # # Draw landmarks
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
                self.make_iris_bbox(lx1, ly1, lx2, ly2, gray, sample))
            if not left_iris or not left_pupil:
                left_iris = [4,0,0,0,0]
                left_pupil = [4,0,0,0,0]
            else:
                left_iris.insert(0, 0)
                left_pupil.insert(0, 1)

            right_iris, right_pupil = list(
                self.make_iris_bbox(rx1, ry1, rx2, ry2, gray, sample))
            if not right_iris or not right_pupil:
                right_iris = [4,0,0,0,0]
                right_pupil = [4,0,0,0,0]

            else:

                right_iris.insert(0, 2)
                right_pupil.insert(0, 3)

            full_list = [left_iris, left_pupil, right_iris, right_pupil]
            to_write = []
            for elem in full_list:
                to_write.append(
                    f"{elem[0]} {' '.join([str(round(v, 6)) for v in elem[1:]])}")
            utilities.save_yolo_labels_to_file(to_write, output)
            # self.draw_eye_bboxes(sample,[left_iris,left_pupil,right_iris,right_pupil])
