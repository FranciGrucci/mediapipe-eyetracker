import cv2
import numpy as np
from ultralytics import YOLO
import torch
from utilities import YOLO_FACE_PT,YOLO_EYE_PT

class DualYOLOEyeDetector:
    def __init__(self, face_model_path, eye_model_path):
        """
        Initialize the dual YOLO detector
        
        Args:
            face_model_path (str): Path to the face detection YOLO model
            eye_model_path (str): Path to the iris/pupil detection YOLO model
        """
        self.face_model = YOLO(face_model_path)
        self.eye_model = YOLO(eye_model_path)
        
        # Set device
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
        
    def detect_faces(self, frame, target_classes=[0]):
        """
        Detect faces in the frame, filtering for specific classes
        
        Args:
            frame: Input image frame
            target_classes: List of class IDs to detect (default: [0] for class 0 only)
            
        Returns:
            List of face bounding boxes [x1, y1, x2, y2]
        """
        # Method 1: Filter during inference (most efficient)
        results = self.face_model(frame, classes=target_classes, verbose=False)
        
        # Method 2: Alternative - filter after inference (use if Method 1 doesn't work)
        # results = self.face_model(frame, verbose=False)
        
        faces = []
        
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    # Get class ID
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    # Additional filter (redundant if using classes parameter above)
                    if class_id in target_classes:
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        
                        # Filter by confidence threshold
                        if confidence > 0.5:
                            faces.append([int(x1), int(y1), int(x2), int(y2), confidence])
        
        return faces
    
    def detect_eyes(self, face_crop, target_classes=None):
        """
        Detect irises and pupils in the cropped face
        
        Args:
            face_crop: Cropped face image
            target_classes: List of class IDs to detect (None = all classes)
                          Example: [0, 1] for iris and pupil classes only
            
        Returns:
            List of eye detections with relative coordinates
        """
        # Use class filtering if specified
        if target_classes is not None:
            results = self.eye_model(face_crop, classes=target_classes, verbose=False)
        else:
            results = self.eye_model(face_crop, verbose=False)
            
        eyes = []
        
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    # Additional filter if target_classes specified and classes param didn't work
                    if target_classes is None or class_id in target_classes:
                        # Filter by confidence threshold
                        if confidence > 0.3:
                            eyes.append({
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'confidence': confidence,
                                'class_id': class_id,
                                'class_name': result.names[class_id] if result.names else f'class_{class_id}'
                            })
        
        return eyes
    
    def map_to_original_coords(self, eye_detections, face_bbox):
        """
        Map eye coordinates from cropped face to original image coordinates
        
        Args:
            eye_detections: List of eye detections with relative coordinates
            face_bbox: Face bounding box [x1, y1, x2, y2]
            
        Returns:
            List of eye detections with absolute coordinates
        """
        face_x1, face_y1, face_x2, face_y2 = face_bbox[:4]
        mapped_eyes = []
        
        for eye in eye_detections:
            rel_x1, rel_y1, rel_x2, rel_y2 = eye['bbox']
            
            # Map to original image coordinates
            abs_x1 = face_x1 + rel_x1
            abs_y1 = face_y1 + rel_y1
            abs_x2 = face_x1 + rel_x2
            abs_y2 = face_y1 + rel_y2
            
            mapped_eye = eye.copy()
            mapped_eye['bbox'] = [abs_x1, abs_y1, abs_x2, abs_y2]
            mapped_eyes.append(mapped_eye)
        
        return mapped_eyes
    
    def draw_detections(self, frame, faces, all_eyes):
        """
        Draw face and eye detections on the frame
        
        Args:
            frame: Original image frame
            faces: List of face detections
            all_eyes: List of all eye detections in original coordinates
            
        Returns:
            Annotated frame
        """
        annotated_frame = frame.copy()
        
        # Draw face bounding boxes
        for face in faces:
            x1, y1, x2, y2, conf = face
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_frame, f'Face: {conf:.2f}', 
                       (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw eye detections
        for eye in all_eyes:
            x1, y1, x2, y2 = eye['bbox']
            conf = eye['confidence']
            class_name = eye['class_name']
            
            # Different colors for different eye parts
            if 'iris' in class_name.lower():
                color = (255, 0, 0)  # Blue for iris
            elif 'pupil' in class_name.lower():
                color = (0, 0, 255)  # Red for pupil
            else:
                color = (255, 255, 0)  # Cyan for other eye parts
            
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated_frame, f'{class_name}: {conf:.2f}', 
                       (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        return annotated_frame
    
    def process_frame(self, frame, face_classes=[0], eye_classes=None):
        """
        Process a single frame through both YOLO models
        
        Args:
            frame: Input frame from webcam
            face_classes: List of face class IDs to detect (default: [0] for class 0 only)
            eye_classes: List of eye class IDs to detect (None = all classes)
                        Example: [0, 1] for iris and pupil only
            
        Returns:
            Annotated frame with detections
        """
        # Detect faces with class filtering
        faces = self.detect_faces(frame, target_classes=face_classes)
        
        all_eyes = []
        
        # Process each detected face
        for face in faces:
            x1, y1, x2, y2 = face[:4]
            
            # Crop face from original image
            face_crop = frame[y1:y2, x1:x2]
            
            if face_crop.size > 0:  # Check if crop is valid
                # Detect eyes in the cropped face with class filtering
                eye_detections = self.detect_eyes(face_crop, target_classes=eye_classes)
                
                # Map eye coordinates back to original image
                mapped_eyes = self.map_to_original_coords(eye_detections, face)
                all_eyes.extend(mapped_eyes)
        
        # Draw all detections
        annotated_frame = self.draw_detections(frame, faces, all_eyes)
        
        return annotated_frame
    
    def view_from_webcam(self):
        # Initialize the detector with your model paths
            # Replace these paths with your actual YOLO model files
            
            
            
            
            # Initialize webcam
            cap = cv2.VideoCapture(0)
            
            # Set webcam properties for better performance
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            
            if not cap.isOpened():
                print("Error: Could not open webcam")
                return
            
            print("Starting dual YOLO eye detection...")
            print("Press 'q' to quit")
            
            # FPS calculation variables
            fps_counter = 0
            fps_timer = cv2.getTickCount()
            # FPS calculation variables
            fps_counter = 0
            fps_timer = cv2.getTickCount()
            current_fps = 0.0
            try:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        print("Error: Could not read frame")
                        break
                    
                    # Process frame through both YOLO models with class filtering
                    # Examples of class filtering:
                    # - Only detect class 0 faces: face_classes=[0]
                    # - Only detect classes 0,1 for eyes: eye_classes=[0, 1]
                    # - Detect all eye classes: eye_classes=None (default)
                    processed_frame = self.process_frame(
                        frame, 
                        face_classes=[0],  # Only detect class 0 faces
                        eye_classes=None   # Detect all eye classes (or specify [0,1] for specific classes)
                    )
                    
                    # Calculate and display FPS
                    fps_counter += 1
                    if fps_counter >= 30:
                        current_fps = 30 / ((cv2.getTickCount() - fps_timer) / cv2.getTickFrequency())
                        fps_timer = cv2.getTickCount()
                        fps_counter = 0
                
                    # Always display FPS on screen
                    cv2.putText(processed_frame, f'FPS: {current_fps:.1f}', 
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                    
                    # Display the frame
                    cv2.imshow('Dual YOLO: Face and Eye Detection', processed_frame)
                    
                    # Break on 'q' key press
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                        
            except KeyboardInterrupt:
                print("\nInterrupted by user")
            
            finally:
                # Cleanup
                cap.release()
                cv2.destroyAllWindows()
                print("Webcam released and windows closed")
