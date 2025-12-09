"""
YOLO Video Inference with SAHI Slicing and ByteTrack Tracking
Counts objects crossing horizontal lines within a defined region
"""

import cv2
import numpy as np
from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from collections import defaultdict
import supervision as sv

# ============================================================================
# CONFIGURATION
# ============================================================================

# Model configuration
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5
MODEL_PATH = "best_model.pt"  # Path to your trained YOLO model


# Video configuration
VIDEO_PATH = "inputs/test_vid_7.mp4"  # Path to input video
SAVE_OUTPUT = False  # Toggle to save output video
OUTPUT_PATH = "outputs/test_vid_7_sahi.mp4"  # Path to save output (set to None to disable)

# Counting region (normalized coordinates 0-1)
REGION = {
    'x1': 0.33,
    'y1': 0.20,
    'x2': 0.80,
    'y2': 0.60
}

# SAHI configuration
SLICE_HEIGHT = 512
SLICE_WIDTH = 512
OVERLAP_HEIGHT_RATIO = 0.2
OVERLAP_WIDTH_RATIO = 0.2

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def denormalize_coords(x1, y1, x2, y2, frame_width, frame_height):
    """Convert normalized coordinates to pixel coordinates"""
    return (
        int(x1 * frame_width),
        int(y1 * frame_height),
        int(x2 * frame_width),
        int(y2 * frame_height)
    )

def is_point_in_region(x, y, region_coords):
    """Check if a point is inside the region"""
    rx1, ry1, rx2, ry2 = region_coords
    return rx1 <= x <= rx2 and ry1 <= y <= ry2

def get_bbox_center(bbox):
    """Get center point of bounding box"""
    x1, y1, x2, y2 = bbox
    return int((x1 + x2) / 2), int((y1 + y2) / 2)

# ============================================================================
# MAIN PROCESSING
# ============================================================================

def main():
    # Load YOLO model
    print(f"Loading model: {MODEL_PATH}")
    yolo_model = YOLO(MODEL_PATH)
    
    # Initialize SAHI detection model
    detection_model = AutoDetectionModel.from_pretrained(
        model_type='yolov8',
        model_path=MODEL_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        device="cpu"  # Change to "cpu" if no GPU available
    )
    
    # Open video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: Cannot open video {VIDEO_PATH}")
        return
    
    # Get video properties
    frame_width = 1080 # int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = 600 # int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video: {frame_width}x{frame_height} @ {fps}fps, {total_frames} frames")
    
    # Convert region to pixel coordinates
    region_px = denormalize_coords(
        REGION['x1'], REGION['y1'], REGION['x2'], REGION['y2'],
        frame_width, frame_height
    )
    rx1, ry1, rx2, ry2 = region_px
    
    # Calculate 1/3 and 2/3 line positions
    region_height = ry2 - ry1
    line_1_3 = ry1 + int(region_height / 3)
    line_2_3 = ry1 + int(2 * region_height / 3)
    
    # Initialize ByteTrack tracker
    byte_tracker = sv.ByteTrack(
        track_activation_threshold=CONFIDENCE_THRESHOLD,
        lost_track_buffer=30,
        minimum_matching_threshold=0.8,
        frame_rate=fps
    )
    
    # Initialize video writer
    writer = None
    if SAVE_OUTPUT:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (frame_width, frame_height))
    
    # Tracking data
    tracked_objects = {}  # {track_id: {'crossed_1_3': bool, 'crossed_2_3': bool}}
    total_count = 0
    frame_idx = 0
    
    print("Processing video...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (1080,600))
        
        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"Processing frame {frame_idx}/{total_frames}")
        
        # Perform SAHI sliced prediction
        result = get_sliced_prediction(
            frame,
            detection_model,
            slice_height=SLICE_HEIGHT,
            slice_width=SLICE_WIDTH,
            overlap_height_ratio=OVERLAP_HEIGHT_RATIO,
            overlap_width_ratio=OVERLAP_WIDTH_RATIO
        )
        
        # Extract detections
        detections = []
        confidences = []
        class_ids = []
        
        for obj in result.object_prediction_list:
            bbox = obj.bbox.to_xyxy()
            x1, y1, x2, y2 = bbox
            center_x, center_y = get_bbox_center(bbox)
            
            # Only keep detections inside the counting region
            if is_point_in_region(center_x, center_y, region_px):
                detections.append([x1, y1, x2, y2])
                confidences.append(obj.score.value)
                class_ids.append(obj.category.id)
        
        # Convert to numpy arrays for ByteTrack
        if len(detections) > 0:
            detections_np = np.array(detections)
            confidences_np = np.array(confidences)
            class_ids_np = np.array(class_ids)
            
            # Create supervision Detections object
            detections_sv = sv.Detections(
                xyxy=detections_np,
                confidence=confidences_np,
                class_id=class_ids_np
            )
            
            # Update tracker
            detections_sv = byte_tracker.update_with_detections(detections_sv)
            
            # Process tracked objects
            for i, track_id in enumerate(detections_sv.tracker_id):
                if track_id is None:
                    continue
                
                bbox = detections_sv.xyxy[i]
                center_x, center_y = get_bbox_center(bbox)
                
                # Initialize tracking record
                if track_id not in tracked_objects:
                    tracked_objects[track_id] = {
                        'crossed_1_3': False,
                        'crossed_2_3': False
                    }
                
                # Check line crossing (1/3 line)
                if not tracked_objects[track_id]['crossed_1_3']:
                    if center_y >= line_1_3:
                        tracked_objects[track_id]['crossed_1_3'] = True
                        total_count += 1
                        print(f"Object {track_id} crossed 1/3 line - Count: {total_count}")
                
                # Check line crossing (2/3 line) - only count if 1/3 not crossed
                elif not tracked_objects[track_id]['crossed_2_3']:
                    if center_y >= line_2_3:
                        tracked_objects[track_id]['crossed_2_3'] = True
                        # Note: We don't increment count here as it already crossed 1/3
                
                # Draw bounding box
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw track ID
                label = f"ID: {track_id}"
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw counting region
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 0, 0), 3)
        cv2.putText(frame, "Counting Region", (rx1, ry1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # Draw 1/3 line
        cv2.line(frame, (rx1, line_1_3), (rx2, line_1_3), (0, 255, 255), 2)
        cv2.putText(frame, "1/3 Line", (rx1 + 10, line_1_3 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        # Draw 2/3 line
        cv2.line(frame, (rx1, line_2_3), (rx2, line_2_3), (255, 0, 255), 2)
        cv2.putText(frame, "2/3 Line", (rx1 + 10, line_2_3 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
        
        # Draw total count
        count_text = f"Total Count: {total_count}"
        cv2.putText(frame, count_text, (30, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.putText(frame, f"Conf Threshold: {CONFIDENCE_THRESHOLD}", 
                        (10, frame_height - 100), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"IOU Threshold: {IOU_THRESHOLD}", 
                        (10, frame_height - 100), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.7, (255, 255, 255), 2)
        
        # Display frame
        cv2.imshow('YOLO Tracking & Counting', frame)
        
        # Write frame to output video
        if writer is not None:
            writer.write(frame)
        
        # Exit on 'q' key
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Processing interrupted by user")
            break
        elif key == ord('p'):
            print("Processing paused by user")
            cv2.waitKey(-1)
    
    # Cleanup
    cap.release()
    if writer is not None:
        writer.release()
        print(f"Output video saved to: {OUTPUT_PATH}")
    cv2.destroyAllWindows()
    
    print(f"\nProcessing complete!")
    print(f"Total objects counted: {total_count}")
    print(f"Unique tracked objects: {len(tracked_objects)}")

# ============================================================================
# RUN
# ============================================================================

if __name__ == "__main__":
    main()