import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict

class ObjectCounter:
    def __init__(self, video_path, model_path, region_coords=None, 
                 conf_threshold=0.5, iou_thresh=0.65, output_path=None):
        """
        Initialize the object counter with YOLO and ByteTrack
        
        Args:
            video_path: Path to input video
            model_path: Path to trained YOLO model (.pt file)
            region_coords: Tuple of (x1_pct, y1_pct, x2_pct, y2_pct) as percentages (0-1)
                          Default: (0.5, 0.2, 0.7, 0.5)
            conf_threshold: Confidence threshold for detections (0-1). Default: 0.5
            output_path: Path to save output video. If None, video is not saved
        """
        self.video_path = video_path
        self.model = YOLO(model_path)
        self.output_path = output_path
        self.conf_threshold = conf_threshold
        self.iou_thresh = iou_thresh
        
        # Set region coordinates (as percentages)
        if region_coords is None:
            self.region_coords = (0.5, 0.2, 0.7, 0.5)
        else:
            self.region_coords = region_coords
        
        # Track which objects have been counted (counted once regardless of line)
        self.counted_objects = set()
        
        # Total count (objects that crossed either 1/3 or 2/3 line)
        self.total_count = 0
        
        # Store last known y-position for each track
        self.track_positions = {}
        
    def get_counting_region(self, frame_width, frame_height):
        """Calculate the counting region coordinates from percentages"""
        x1_pct, y1_pct, x2_pct, y2_pct = self.region_coords
        
        x1 = int(frame_width * x1_pct)
        y1 = int(frame_height * y1_pct)
        x2 = int(frame_width * x2_pct)
        y2 = int(frame_height * y2_pct)
        
        # Calculate 1/3 and 2/3 horizontal lines within the region
        region_height = y2 - y1
        y_one_third = y1 + int(region_height / 3)
        y_two_third = y1 + int(2 * region_height / 3)
        
        return x1, y1, x2, y2, y_one_third, y_two_third
    
    def is_in_region(self, cx, cy, x1, y1, x2, y2):
        """Check if center point is within the counting region"""
        return x1 <= cx <= x2 and y1 <= cy <= y2
    
    def draw_counting_region(self, frame, x1, y1, x2, y2, y_one_third, y_two_third):
        """Draw the counting region and lines on frame"""
        # Draw main counting region
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw 1/3 line
        cv2.line(frame, (x1, y_one_third), (x2, y_one_third), (255, 0, 0), 2)
        cv2.putText(frame, "1/3 Line", (x1 + 5, y_one_third - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # Draw 2/3 line
        cv2.line(frame, (x1, y_two_third), (x2, y_two_third), (0, 0, 255), 2)
        cv2.putText(frame, "2/3 Line", (x1 + 5, y_two_third - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        return frame
    
    def process_video(self):
        """Process video with YOLO detection and ByteTrack tracking"""
        cap = cv2.VideoCapture(self.video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video {self.video_path}")
            return
        
        # Get video properties
        frame_width = 1080 #int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = 720 # int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        # Calculate counting region
        x1, y1, x2, y2, y_one_third, y_two_third = self.get_counting_region(
            frame_width, frame_height
        )
        
        # Video writer (only if output_path is provided)
        out = None
        if self.output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(self.output_path, fourcc, fps, 
                                    (frame_width, frame_height))
        
        frame_count = 0
        
        print("Processing video...")
        print(f"Counting region: [{x1}, {y1}, {x2}, {y2}]")
        print(f"Region percentages: {self.region_coords}")
        print(f"Confidence threshold: {self.conf_threshold}")
        print(f"1/3 line at y={y_one_third}, 2/3 line at y={y_two_third}")
        print(f"Save output: {self.output_path is not None}")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (1080, 720))
            frame_count += 1
            
            # Run YOLO with ByteTrack (tracker is built into ultralytics)
            results = self.model.track(frame, persist=True, tracker="bytetrack.yaml",
                                        conf=self.conf_threshold, iou=self.iou_thresh)
            
            # Draw counting region
            frame = self.draw_counting_region(frame, x1, y1, x2, y2, 
                                            y_one_third, y_two_third)
            
            # Process detections
            if results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                classes = results[0].boxes.cls.cpu().numpy().astype(int)
                confidences = results[0].boxes.conf.cpu().numpy()
                
                for box, track_id, cls, conf in zip(boxes, track_ids, classes, confidences):
                    x1_box, y1_box, x2_box, y2_box = box
                    
                    # Calculate center point
                    cx = int((x1_box + x2_box) / 2)
                    cy = int((y1_box + y2_box) / 2)
                    
                    # Check if object is in counting region
                    if self.is_in_region(cx, cy, x1, y1, x2, y2):
                        # Draw bounding box
                        cv2.rectangle(frame, (int(x1_box), int(y1_box)),
                                    (int(x2_box), int(y2_box)), (0, 255, 255), 2)
                        
                        # Draw center point
                        cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)
                        
                        # Draw track ID
                        label = f"ID:{track_id} {self.model.names[cls]} {conf:.2f}"
                        cv2.putText(frame, label, (int(x1_box), int(y1_box) - 10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                        
                        # Check if object has previous position
                        if track_id in self.track_positions:
                            prev_y = self.track_positions[track_id]
                            
                            # Check if object crossed either line (moving downward)
                            # Only count once per object
                            if track_id not in self.counted_objects:
                                crossed_line = False
                                
                                # Check 1/3 line crossing
                                if prev_y < y_one_third <= cy:
                                    crossed_line = True
                                    line_name = "1/3"
                                
                                # Check 2/3 line crossing
                                elif prev_y < y_two_third <= cy:
                                    crossed_line = True
                                    line_name = "2/3"
                                
                                # Count the object if it crossed any line
                                if crossed_line:
                                    self.counted_objects.add(track_id)
                                    self.total_count += 1
                                    print(f"Object {track_id} crossed {line_name} line! Total count: {self.total_count}")
                        
                        # Update position
                        self.track_positions[track_id] = cy
            
            # Display count on frame
            cv2.putText(frame, f"Total Count: {self.total_count}", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Frame: {frame_count}", 
                        (10, frame_height - 100), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"IOU Threshold: {self.iou_thresh}", 
                        (10, frame_height - 140), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Conf Threshold: {self.conf_threshold}", 
                        (10, frame_height - 180), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.7, (255, 255, 255), 2)
            
            # Write frame (only if output is enabled)
            if out is not None:
                out.write(frame)
            
            # Display frame (optional - comment out for faster processing)
            cv2.imshow('Object Counting', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                cv2.waitKey(-1)
        
        # Release resources
        cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()
        
        print("\n" + "="*50)
        print("Processing complete!")
        print(f"Total objects counted: {self.total_count}")
        if self.output_path:
            print(f"Output saved to: {self.output_path}")
        print("="*50)


if __name__ == "__main__":
    # Configuration
    MODEL_PATH = "best_model.pt"  # Path to your trained YOLO model
    VIDEO_PATH = "inputs/test_vid_6.mp4"  # Path to input video
    OUTPUT_PATH = "outputs/test_vid_6.mp4"  # Path to save output (set to None to disable)
    # OUTPUT_PATH = None

    # Counting region as percentages (x1, y1, x2, y2) where 0.0 = 0% and 1.0 = 100%
    # Default: x1=50%, y1=20%, x2=70%, y2=50%
    REGION_COORDS = (0.33, 0.2, 0.80, 0.6)
    
    # Confidence threshold for detections (0.0 to 1.0)
    IOU_THRESHOLD = 0.5
    CONFIDENCE_THRESHOLD = 0.5
    
    # Create counter and process video
    counter = ObjectCounter(
        video_path=VIDEO_PATH,
        model_path=MODEL_PATH,
        region_coords=REGION_COORDS,
        conf_threshold=CONFIDENCE_THRESHOLD,
        iou_thresh=IOU_THRESHOLD,
        output_path=OUTPUT_PATH  # Set to None to disable video saving
    )
    counter.process_video()