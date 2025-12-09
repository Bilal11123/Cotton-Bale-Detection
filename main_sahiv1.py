import cv2
import numpy as np
from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
import supervision as sv
from collections import defaultdict

class ObjectCounter:
    """
    YOLO-based object detection and counting with ByteTrack and SAHI.
    Counts objects crossing specific lines in a defined region.
    """
    
    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.25,
        region_coords: dict = None,
        use_sahi: bool = True,
        slice_height: int = 512,
        slice_width: int = 512,
        overlap_ratio: float = 0.2
    ):
        """
        Initialize the object counter.
        
        Args:
            model_path: Path to YOLO model weights
            confidence_threshold: Confidence threshold for detections (0-1)
            region_coords: Dict with keys 'x1', 'y1', 'x2', 'y2' as percentages (0-100)
            use_sahi: Whether to use SAHI for sliced inference
            slice_height: Height of slices for SAHI
            slice_width: Width of slices for SAHI
            overlap_ratio: Overlap ratio between slices
        """
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.use_sahi = use_sahi
        
        # Default region coordinates (33%, 20%, 80%, 60%)
        if region_coords is None:
            region_coords = {'x1': 33, 'y1': 20, 'x2': 80, 'y2': 60}
        self.region_coords = region_coords
        
        # SAHI configuration
        if use_sahi:
            self.sahi_model = AutoDetectionModel.from_pretrained(
                model_type='yolov8',
                model_path=model_path,
                confidence_threshold=confidence_threshold,
                device='cuda:0'  # Change to 'cpu' if no GPU
            )
            self.slice_height = slice_height
            self.slice_width = slice_width
            self.overlap_ratio = overlap_ratio
        
        # ByteTrack tracker
        self.tracker = sv.ByteTrack()
        
        # Tracking state
        self.track_history = defaultdict(lambda: {'crossed_1_3': False, 'crossed_2_3': False})
        self.count_1_3 = 0
        self.count_2_3 = 0
        
    def calculate_region_lines(self, frame_height, frame_width):
        """Calculate region boundaries and crossing lines in pixel coordinates."""
        x1 = int(frame_width * self.region_coords['x1'] / 100)
        y1 = int(frame_height * self.region_coords['y1'] / 100)
        x2 = int(frame_width * self.region_coords['x2'] / 100)
        y2 = int(frame_height * self.region_coords['y2'] / 100)
        
        # Calculate 1/3 and 2/3 lines within the region
        region_height = y2 - y1
        line_1_3 = y1 + region_height // 3
        line_2_3 = y1 + 2 * region_height // 3
        
        return x1, y1, x2, y2, line_1_3, line_2_3
    
    def is_point_in_region(self, x, y, x1, y1, x2, y2):
        """Check if a point is inside the counting region."""
        return x1 <= x <= x2 and y1 <= y <= y2
    
    def detect_objects(self, frame):
        """Run detection using YOLO or SAHI."""
        if self.use_sahi:
            result = get_sliced_prediction(
                frame,
                self.sahi_model,
                slice_height=self.slice_height,
                slice_width=self.slice_width,
                overlap_height_ratio=self.overlap_ratio,
                overlap_width_ratio=self.overlap_ratio
            )
            
            # Convert SAHI results to supervision format
            detections = []
            for obj in result.object_prediction_list:
                bbox = obj.bbox.to_xyxy()
                detections.append({
                    'bbox': bbox,
                    'confidence': obj.score.value,
                    'class_id': obj.category.id
                })
            
            if detections:
                xyxy = np.array([d['bbox'] for d in detections])
                confidence = np.array([d['confidence'] for d in detections])
                class_id = np.array([d['class_id'] for d in detections])
                
                detections_sv = sv.Detections(
                    xyxy=xyxy,
                    confidence=confidence,
                    class_id=class_id
                )
            else:
                detections_sv = sv.Detections.empty()
        else:
            results = self.model(frame, conf=self.confidence_threshold, verbose=False)[0]
            detections_sv = sv.Detections.from_ultralytics(results)
        
        return detections_sv
    
    def update_counts(self, detections, x1, y1, x2, y2, line_1_3, line_2_3):
        """Update object counts based on tracking and line crossing."""
        if len(detections) == 0:
            return
        
        # Update tracker
        tracked_detections = self.tracker.update_with_detections(detections)
        
        if tracked_detections.tracker_id is None:
            return
        
        # Process each tracked object
        for i, track_id in enumerate(tracked_detections.tracker_id):
            bbox = tracked_detections.xyxy[i]
            
            # Calculate center point of bounding box
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2
            
            # Check if object is in the counting region
            if self.is_point_in_region(cx, cy, x1, y1, x2, y2):
                track_data = self.track_history[track_id]
                
                # Check 1/3 line crossing (moving down)
                if cy >= line_1_3 and not track_data['crossed_1_3'] and not track_data['crossed_2_3']:
                    track_data['crossed_1_3'] = True
                    self.count_1_3 += 1
                
                # Check 2/3 line crossing (moving down)
                elif cy >= line_2_3 and not track_data['crossed_2_3']:
                    if not track_data['crossed_1_3']:
                        # Object crossed 2/3 line without crossing 1/3 line first
                        self.count_2_3 += 1
                        track_data['crossed_2_3'] = True
                    # If already crossed 1/3, don't count again
    
    def draw_annotations(self, frame, detections, x1, y1, x2, y2, line_1_3, line_2_3):
        """Draw bounding boxes, region, lines, and counts on the frame."""
        annotated_frame = frame.copy()
        
        # Draw counting region
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        
        # Draw 1/3 and 2/3 lines
        cv2.line(annotated_frame, (x1, line_1_3), (x2, line_1_3), (0, 255, 0), 2)
        cv2.line(annotated_frame, (x1, line_2_3), (x2, line_2_3), (0, 0, 255), 2)
        
        # Draw labels for lines
        cv2.putText(annotated_frame, "1/3 Line", (x1 + 5, line_1_3 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(annotated_frame, "2/3 Line", (x1 + 5, line_2_3 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Draw bounding boxes with tracker IDs
        if len(detections) > 0 and detections.tracker_id is not None:
            for i, track_id in enumerate(detections.tracker_id):
                bbox = detections.xyxy[i]
                x1_box, y1_box, x2_box, y2_box = map(int, bbox)
                
                # Draw bounding box
                cv2.rectangle(annotated_frame, (x1_box, y1_box), (x2_box, y2_box), (0, 255, 255), 2)
                
                # Draw tracker ID
                cv2.putText(annotated_frame, f"ID: {track_id}", (x1_box, y1_box - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        # Draw count information
        count_bg_height = 80
        cv2.rectangle(annotated_frame, (10, 10), (300, 10 + count_bg_height), (0, 0, 0), -1)
        cv2.putText(annotated_frame, f"1/3 Line Count: {self.count_1_3}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"2/3 Line Count: {self.count_2_3}", (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        return annotated_frame
    
    def process_video(
        self,
        video_path: str,
        output_path: str = None,
        display: bool = True
    ):
        """
        Process video and count objects crossing the lines.
        
        Args:
            video_path: Path to input video
            output_path: Path to save output video (optional)
            display: Whether to display video during processing
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
        
        # Get video properties
        frame_width = 1080 # int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = 600 # int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Calculate region and line coordinates
        x1, y1, x2, y2, line_1_3, line_2_3 = self.calculate_region_lines(frame_height, frame_width)
        
        # Initialize video writer if output path is provided
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        
        frame_count = 0
        
        print(f"Processing video: {video_path}")
        print(f"Total frames: {total_frames}")
        print(f"Region: ({x1}, {y1}) to ({x2}, {y2})")
        print(f"1/3 Line at y={line_1_3}, 2/3 Line at y={line_2_3}")
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                frame = cv2.resize(frame, (1080, 600))
                if not ret:
                    break
                
                frame_count += 1
                
                # Detect objects
                detections = self.detect_objects(frame)
                
                # Update counts
                self.update_counts(detections, x1, y1, x2, y2, line_1_3, line_2_3)
                
                # Get tracked detections for visualization
                if len(detections) > 0:
                    tracked_detections = self.tracker.update_with_detections(detections)
                else:
                    tracked_detections = detections
                
                # Draw annotations
                annotated_frame = self.draw_annotations(
                    frame, tracked_detections, x1, y1, x2, y2, line_1_3, line_2_3
                )
                
                # Write frame to output video
                if writer:
                    writer.write(annotated_frame)
                
                # Display frame
                if display:
                    cv2.imshow('Object Counting', annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("Processing interrupted by user")
                        break
                
                # Progress update
                if frame_count % 30 == 0:
                    print(f"Processed {frame_count}/{total_frames} frames - "
                          f"1/3 Count: {self.count_1_3}, 2/3 Count: {self.count_2_3}")
        
        finally:
            cap.release()
            if writer:
                writer.release()
            if display:
                cv2.destroyAllWindows()
        
        print(f"\nProcessing complete!")
        print(f"Final 1/3 Line Count: {self.count_1_3}")
        print(f"Final 2/3 Line Count: {self.count_2_3}")
        print(f"Total unique objects: {self.count_1_3 + self.count_2_3}")


# Example usage
if __name__ == "__main__":
    # Configuration
    MODEL_PATH = "best_model.pt"  # Path to your trained YOLO model
    VIDEO_PATH = "inputs/test_vid_7.mp4"  # Path to input video
    OUTPUT_PATH = "outputs/test_vid_7_sahi.mp4"  # Path to save output (set to None to disable)
    # OUTPUT_PATH = None
    
    # Region coordinates as percentages (x1, y1, x2, y2)
    REGION_COORDS = {
        'x1': 33,  # 33% from left
        'y1': 20,  # 20% from top
        'x2': 80,  # 80% from left
        'y2': 60   # 60% from top
    }
    
    # Confidence threshold
    CONFIDENCE_THRESHOLD = 0.4
    
    # Initialize counter
    counter = ObjectCounter(
        model_path=MODEL_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        region_coords=REGION_COORDS,
        use_sahi=True,           # Set to False to disable SAHI
        slice_height=512,        # SAHI slice dimensions
        slice_width=512,
        overlap_ratio=0.2
    )
    
    # Process video
    counter.process_video(
        video_path=VIDEO_PATH,
        output_path=OUTPUT_PATH,  # Set to None to disable saving
        display=True               # Set to False to disable live display
    )