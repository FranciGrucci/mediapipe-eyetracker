import cv2
import numpy as np
from ultralytics import YOLO
import torch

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
        
        # Draw face bounding boxes (keeping rectangles for faces)
        for face in faces:
            x1, y1, x2, y2, conf = face
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_frame, f'Face: {conf:.2f}', 
                    (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Group eyes by proximity to compute eye centers
        eye_centers = {}  # Will store iris and pupil centers for each eye
        
        # Draw eye detections as circles
        for eye in all_eyes:
            x1, y1, x2, y2 = eye['bbox']
            conf = eye['confidence']
            class_name = eye['class_name']
            
            # Calculate center and radius for circle
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            radius = int(max((x2 - x1), (y2 - y1)) / 2)
            
            # Different colors for different eye parts
            if 'iris' in class_name.lower():
                color = (0, 255, 0)  # Blue for iris
                eye_key = f"eye_{center_x//50}_{center_y//50}"  # Rough grouping by location
                if eye_key not in eye_centers:
                    eye_centers[eye_key] = {}
                eye_centers[eye_key]['iris'] = (center_x, center_y)
            elif 'pupil' in class_name.lower():
                color = (0, 0, 255)  # Red for pupil
                eye_key = f"eye_{center_x//50}_{center_y//50}"  # Rough grouping by location
                if eye_key not in eye_centers:
                    eye_centers[eye_key] = {}
                eye_centers[eye_key]['pupil'] = (center_x, center_y)
            else:
                color = (255, 255, 0)  # Cyan for other eye parts
            
            # Draw circle instead of rectangle
            cv2.circle(annotated_frame, (center_x, center_y), radius, color, 1)
            # cv2.putText(annotated_frame, f'{class_name}: {conf:.2f}', 
            #         (center_x - 30, center_y - radius - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Draw eye centers in yellow
        for eye_key, centers in eye_centers.items():
            if 'iris' in centers and 'pupil' in centers:
                # Compute average center between iris and pupil
                iris_center = centers['iris']
                pupil_center = centers['pupil']
                
                eye_center_x = int((iris_center[0] + pupil_center[0]) / 2)
                eye_center_y = int((iris_center[1] + pupil_center[1]) / 2)
                
                # Draw eye center as yellow circle
                cv2.circle(annotated_frame, (eye_center_x, eye_center_y), 1, (0, 255, 255), -1)  # Yellow filled circle
                # cv2.putText(annotated_frame, 'Eye Center', 
                #         (eye_center_x - 25, eye_center_y - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)
            elif 'iris' in centers and 'pupil' not in centers: 
                # Compute average center between iris and pupil
                iris_center = centers['iris']
                
                eye_center_x = int(iris_center[0]) 
                eye_center_y = int(iris_center[1]) 
                cv2.circle(annotated_frame, (eye_center_x, eye_center_y), 1, (0, 255, 255), -1)  # Yellow filled circle
            elif 'iris' not in centers and 'pupil' in centers:
                # Compute average center between iris and pupil
                pupil_center = centers['pupil']
                
                eye_center_x = int(pupil_center[0])
                eye_center_y = int(pupil_center[1])
                
            # Draw eye center as yellow circle
                cv2.circle(annotated_frame, (eye_center_x, eye_center_y), 1, (0, 255, 255), -1)  # Yellow filled circle
            # cv2.putText(annotated_frame, 'Eye Center', 
            #         (eye_center_x - 25, eye_center_y - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)
        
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

    def process_video(self, input_video_path, output_video_path=None, face_classes=[0], eye_classes=None, 
                 show_preview=False, save_txt=False, txt_output_dir=None):
        """
        Process a video file through both YOLO models and save annotated output
        
        Args:
            input_video_path (str): Path to input video file
            output_video_path (str): Path for output video (optional, auto-generated if None)
            face_classes (list): List of face class IDs to detect (default: [0] for class 0 only)
            eye_classes (list): List of eye class IDs to detect (None = all classes)
            show_preview (bool): Whether to show live preview while processing
            save_txt (bool): Whether to save bounding box predictions as text files
            txt_output_dir (str): Directory to save text files (optional, auto-generated if None)
            
        Returns:
            dict: Dictionary containing paths to saved files
                {'video': video_path, 'txt_dir': txt_directory} or None if failed
        """
        # Open input video
        cap = cv2.VideoCapture(input_video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video file: {input_video_path}")
            return None
        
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
        
        print(f"Video properties:")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps:.2f}")
        print(f"  Total frames: {total_frames}")
        print(f"  Duration: {duration:.2f} seconds")
        
        # Generate output path if not provided
        if output_video_path is None:
            import os
            base_name = os.path.splitext(os.path.basename(input_video_path))[0]
            output_video_path = f"{base_name}_annotated.mp4"
        
        # Generate txt output directory if save_txt is enabled
        if save_txt:
            import os
            if txt_output_dir is None:
                base_name = os.path.splitext(os.path.basename(input_video_path))[0]
                txt_output_dir = f"{base_name}_predictions"
            
            # Create txt output directory
            os.makedirs(txt_output_dir, exist_ok=True)
            print(f"Text predictions will be saved to: {txt_output_dir}")
        
        # Create video writer with proper FPS
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print(f"Error: Could not create output video: {output_video_path}")
            cap.release()
            return None
        
        print(f"Processing video...")
        print(f"Output will be saved to: {output_video_path}")
        
        # Create classes file if saving txt predictions
        # if save_txt:
        #     self._create_classes_file(txt_output_dir, self.face_model, self.eye_model)
        
        # Processing variables
        frame_count = 0
        start_time = cv2.getTickCount()
        last_progress_time = start_time
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame through both YOLO models with class filtering
                processed_frame = self.process_frame(
                    frame, 
                    face_classes=face_classes,
                    eye_classes=eye_classes
                )
                
                # Save predictions to text file if requested
                if save_txt:
                    self._save_frame_predictions(
                        frame, frame_count, txt_output_dir, 
                        face_classes, eye_classes, width, height
                    )
                
                # Add frame counter and progress info
                frame_count += 1
                progress = (frame_count / total_frames) * 100 if total_frames > 0 else 0
                
                # Calculate current processing FPS with better precision
                current_time = cv2.getTickCount()
                elapsed_time = (current_time - start_time) / cv2.getTickFrequency()
                processing_fps = frame_count / elapsed_time if elapsed_time > 0 else 0
                
                # Calculate instantaneous FPS (over last second)
                time_since_last_progress = (current_time - last_progress_time) / cv2.getTickFrequency()
                
                # Add processing info to frame
                cv2.putText(processed_frame, f'Frame: {frame_count}/{total_frames} ({progress:.1f}%)', 
                        (10, height - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(processed_frame, f'Avg FPS: {processing_fps:.2f}', 
                        (10, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Write frame to output video
                out.write(processed_frame)
                
                # Show preview if requested
                if show_preview:
                    cv2.imshow('Video Processing Preview', processed_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("Processing interrupted by user")
                        break
                    elif key == ord('p'):  # Pause/unpause
                        print("Paused. Press any key to continue...")
                        pause_start = cv2.getTickCount()
                        cv2.waitKey(0)
                        pause_end = cv2.getTickCount()
                        # Adjust start_time to account for pause duration
                        pause_duration = pause_end - pause_start
                        start_time += pause_duration
                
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
            print("\nProcessing interrupted by user")
        
        except Exception as e:
            print(f"Error during processing: {str(e)}")
        
        finally:
            # Cleanup
            cap.release()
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
            print(f"Processed {frame_count} frames in {total_time:.2f} seconds")
            print(f"Average processing FPS: {avg_fps:.2f}")
            print(f"Processing speed: {speed_factor:.2f}x real-time")
            print(f"Output saved to: {output_video_path}")
            if save_txt:
                print(f"Text predictions saved to: {txt_output_dir}")
            
            return {
                'video': output_video_path,
                'txt_dir': txt_output_dir if save_txt else None
            }

    def _save_frame_predictions(self, frame, frame_number, txt_output_dir, face_classes, eye_classes, frame_width, frame_height):
        """
        Save bounding box predictions for a single frame in YOLO format
        
        Args:
            frame: Current frame
            frame_number: Current frame number
            txt_output_dir: Directory to save text files
            face_classes: Face classes to detect
            eye_classes: Eye classes to detect
            frame_width: Frame width for normalization
            frame_height: Frame height for normalization
        """
        import os
        
        # Create filename for this frame
        txt_filename = os.path.join(txt_output_dir, f"frame_{frame_number:06d}.txt")
        
        predictions = []
        
        # Get face detections
        faces = self.detect_faces(frame, target_classes=face_classes)
        
        # Process each face and get eye predictions
        all_eyes = []
        for face in faces:
            x1, y1, x2, y2, conf = face
            
            # Get eye detections for this face
            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size > 0:
                eye_detections = self.detect_eyes(face_crop, target_classes=eye_classes)
                mapped_eyes = self.map_to_original_coords(eye_detections, face)
                all_eyes.extend(mapped_eyes)
        
        # Add only eye predictions with custom class mapping
        # 0: left iris, 1: left pupil, 2: right iris, 3: right pupil
        for eye in all_eyes:
            x1, y1, x2, y2 = eye['bbox']
            conf = eye['confidence']
            original_class_id = eye['class_id']
            
            # Convert eye bbox to absolute pixel coordinates (not normalized)
            eye_center_x = (x1 + x2) / 2 / frame_width
            eye_center_y = (y1 + y2) / 2 / frame_height
            eye_width = (x2 - x1) / frame_width
            eye_height = (y2 - y1) / frame_height
            
            # Use original class_id directly (0: left iris, 1: left pupil, 2: right iris, 3: right pupil)
            predictions.append(f"{original_class_id} {eye_center_x:.2f} {eye_center_y:.2f} {eye_width:.2f} {eye_height:.2f} {conf:.6f}")
        
        # Write predictions to file
        with open(txt_filename, 'w') as f:
            for pred in predictions:
                f.write(pred + " 1" +'\n')

