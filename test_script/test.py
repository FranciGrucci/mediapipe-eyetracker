import cv2
import numpy as np
from mediapipe.framework.formats import landmark_pb2


def eye_landmark_test(rgb_image,detection_result):
    """function for testing get_eye_landmarks() in utilities.py

    Args:
        rgb_image (numpy Array): Input image as image.numpy_view()
        detection_result: output of get_eye_landmarks() in utilities.py
    Returns:
        plot all the landmarks on the input image 
    """
    annotated_image = np.copy(rgb_image)

    cv2.circle(annotated_image, detection_result["left_iris_center"], 2, (255, 0, 0), -1)
    cv2.circle(annotated_image, detection_result["right_iris_center"], 2, (255, 0, 0), -1)

    for landmark in detection_result["left_iris_landmarks"]:
        x = landmark[0]
        y = landmark[1]
        cv2.circle(annotated_image, (x, y), 2, (0, 255, 0), -1)
    
    for landmark in detection_result["right_iris_landmarks"]:
        x = landmark[0]
        y = landmark[1]
        cv2.circle(annotated_image, (x, y), 2, (0, 255, 0), -1)
    
    for landmark in detection_result["left_pupil_landmarks"]:
        x = landmark[0]
        y = landmark[1]
        cv2.circle(annotated_image, (x, y), 2, (0, 0, 255), -1)
    
    for landmark in detection_result["right_pupil_landmarks"]:
        x = landmark[0]
        y = landmark[1]
        cv2.circle(annotated_image, (x, y), 2, (0, 0, 255), -1)

    return annotated_image

def draw_iris_pupils_and_centers_landmarks_on_image(rgb_image, detection_result,pupil_scale_factor):
    """Plot Irises, pupils and centers directly form mediapipe output

    Args:
        rgb_image (numpy Array): Input image as image.numpy_view()
        detection_result: Detection result obtained as detection_result = detector.detect(image) from mediapipe
        pupil_scale_factor (int): Iris landmarks scale factor
    """
    face_landmarks_list = detection_result.face_landmarks
    annotated_image = np.copy(rgb_image)

    # Loop through the detected faces to visualize.
    for idx in range(len(face_landmarks_list)):
        face_landmarks = face_landmarks_list[idx]

        # Draw the face landmarks.
        face_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        face_landmarks_proto.landmark.extend([
        landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in face_landmarks
        ])

    # Define iris landmark indices (MediaPipe face mesh)
    # Left iris: 468-477 (5 points around iris + center)
    # Right iris: 473-477 (5 points around iris + center)
    left_iris = [469, 470, 471, 472]    # Left iris boundary points
    right_iris = [474, 475, 476, 477]   # Right iris boundary points
    left_iris_center = 468               # Left iris center
    right_iris_center = 473             # Right iris center
    
    # Combine all iris points
    iris_landmarks = left_iris + right_iris + [left_iris_center, right_iris_center]
    iris_centers = [left_iris_center, right_iris_center]
    
    # Draw iris landmarks, pupil landmarks, and iris centers
    for i, landmark in enumerate(face_landmarks):
        if i in iris_landmarks:
            x = int(landmark.x * annotated_image.shape[1])
            y = int(landmark.y * annotated_image.shape[0])
            
            if i in iris_centers:
                # Draw iris center (red dot)
                cv2.circle(annotated_image, (x, y), 2, (255, 0, 0), -1)
                
                # Draw pupil landmarks around the center (1/3 distance from center)
                # Create pupil points at 1/3 the distance of iris boundary points
                center_landmark = landmark
                
                # Find corresponding iris boundary points
                if i == left_iris_center:
                    boundary_indices = left_iris
                else:  # right_iris_center
                    boundary_indices = right_iris
                
                # Draw pupil landmarks
                for boundary_idx in boundary_indices:
                    boundary_landmark = face_landmarks[boundary_idx]
                    
                    # Calculate pupil position (1/3 distance from center to boundary)
                    pupil_x = center_landmark.x + (boundary_landmark.x - center_landmark.x) / pupil_scale_factor
                    pupil_y = center_landmark.y + (boundary_landmark.y - center_landmark.y) / pupil_scale_factor
                    
                    # Convert to pixel coordinates
                    pupil_pixel_x = int(pupil_x * annotated_image.shape[1])
                    pupil_pixel_y = int(pupil_y * annotated_image.shape[0])
                    
                    # Draw pupil landmark (black dot)
                    cv2.circle(annotated_image, (pupil_pixel_x, pupil_pixel_y), 1, (0, 0, 255), -1)
            
            else:
                # Draw iris boundary landmarks (green dots)
                cv2.circle(annotated_image, (x, y), 2, (0, 255, 0), -1)
    return annotated_image