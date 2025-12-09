import cv2
from ultralytics import YOLO
import numpy as np

def calculate_iou(box1, box2):
    """Calculate Intersection over Union between two boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0

def filter_overlapping_boxes(boxes, track_ids, confidences, classes, iou_threshold=0.5):
    """
    Filter out overlapping boxes by keeping only the highest confidence detection.
    This helps prevent counting the same object multiple times when two objects are close.
    
    Args:
        boxes: Array of bounding boxes
        track_ids: Array of track IDs
        confidences: Array of confidence scores
        classes: Array of class IDs
        iou_threshold: IoU threshold for considering boxes as overlapping
    
    Returns:
        Filtered boxes, track_ids, confidences, classes
    """
    if len(boxes) == 0:
        return boxes, track_ids, confidences, classes
    
    # Sort by confidence (descending)
    sorted_indices = np.argsort(confidences)[::-1]
    
    keep_indices = []
    
    for i in sorted_indices:
        should_keep = True
        box_i = boxes[i]
        
        # Check against already kept boxes
        for j in keep_indices:
            box_j = boxes[j]
            iou = calculate_iou(box_i, box_j)
            
            # If high overlap, don't keep this box (keep the higher confidence one)
            if iou > iou_threshold:
                should_keep = False
                break
        
        if should_keep:
            keep_indices.append(i)
    
    # Return filtered arrays
    return (boxes[keep_indices], 
            track_ids[keep_indices], 
            confidences[keep_indices], 
            classes[keep_indices])

def check_line_crossing(track_history, line_y, tolerance=5, min_track_length=5):
    """
    Check if object has crossed the line moving downward.
    
    Args:
        track_history: List of (x, y) positions over time
        line_y: Y coordinate of the counting line
        tolerance: Pixel tolerance for line crossing
        min_track_length: Minimum number of positions before counting (prevents false positives)
    
    Returns:
        True if object crossed line from top to bottom
    """
    if len(track_history) < min_track_length:
        return False
    
    # Check recent positions for line crossing
    for i in range(len(track_history) - 1):
        prev_y = track_history[i][1]
        curr_y = track_history[i + 1][1]
        
        # Object was above line and is now below line (moving down)
        if prev_y < line_y - tolerance and curr_y >= line_y - tolerance:
            return True
    
    return False

def draw_counting_region(frame, region, line_y):
    """Draw the counting region and line on the frame."""
    h, w = frame.shape[:2]
    x1 = int(region[0] * w / 100)
    y1 = int(region[1] * h / 100)
    x2 = int(region[2] * w / 100)
    y2 = int(region[3] * h / 100)
    
    # Draw region rectangle
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 0), -1)
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
    
    # Draw counting line (horizontal line at center of region)
    cv2.line(frame, (x1, line_y), (x2, line_y), (0, 0, 255), 3)
    cv2.putText(frame, "COUNTING LINE", (x1 + 5, line_y - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    # Draw arrow to show direction
    arrow_x = x1 + (x2 - x1) // 2
    cv2.arrowedLine(frame, (arrow_x, line_y - 40), (arrow_x, line_y + 40), 
                    (0, 255, 0), 3, tipLength=0.3)
    
    return frame

def run_inference(model_path, video_path, output_path=None, 
                  region=(50, 20, 70, 50), conf_threshold=0.5,
                  iou_threshold=0.5, min_track_length=5):
    """
    Run YOLO inference with ByteTrack on video with line-crossing counting.
    
    Args:
        model_path: Path to trained YOLO model (.pt file)
        video_path: Path to input video
        output_path: Path to save output video (optional)
        region: (x1%, y1%, x2%, y2%) - counting region as percentages
        conf_threshold: Confidence threshold for detections
        iou_threshold: IoU threshold for filtering overlapping boxes (0.3-0.7)
        min_track_length: Minimum track history before counting (prevents false positives)
    """
    # Load model
    print(f"Loading model from {model_path}...")
    model = YOLO(model_path)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    # Get video properties
    frame_w = 1260 # int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = 720 # int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Calculate counting line (center of region)
    y1_pct, y2_pct = region[1], region[3]
    line_y = int(((y1_pct + y2_pct) / 2) * frame_h / 100)
    
    print(f"Video: {frame_w}x{frame_h} @ {fps} FPS, {total_frames} frames")
    print(f"Counting line at Y={line_y} pixels")
    print(f"Using ByteTrack for object tracking")
    print(f"IoU threshold for overlap filtering: {iou_threshold}")
    print(f"Minimum track length before counting: {min_track_length}")
    print(f"Confidence threshold: {conf_threshold}")
    print(f"{'='*60}")
    
    # Setup video writer
    out = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))
    
    # Tracking data
    track_history = {}  # track_id: list of (x, y) positions
    counted_ids = set()  # Set of track IDs that have been counted
    total_count = 0
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (1260, 720))
            frame_count += 1
            
            # Run inference with tracking enabled (ByteTrack)
            # persist=True keeps the tracker alive between frames
            results = model.track(
                frame, 
                conf=conf_threshold, 
                persist=True,
                tracker="botsort.yaml",  # Use ByteTrack
                verbose=False
            )[0]
            
            # Draw counting region and line
            frame = draw_counting_region(frame, region, line_y)
            
            # Process tracked objects
            if results.boxes.id is not None:
                boxes = results.boxes.xyxy.cpu().numpy()
                track_ids = results.boxes.id.cpu().numpy().astype(int)
                confidences = results.boxes.conf.cpu().numpy()
                classes = results.boxes.cls.cpu().numpy().astype(int)
                
                # Filter overlapping boxes to prevent duplicate counting
                boxes, track_ids, confidences, classes = filter_overlapping_boxes(
                    boxes, track_ids, confidences, classes, iou_threshold
                )
                
                for box, track_id, conf, cls in zip(boxes, track_ids, confidences, classes):
                    x1, y1, x2, y2 = box
                    label = model.names[cls]
                    
                    # Calculate center point
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    
                    # Update track history
                    if track_id not in track_history:
                        track_history[track_id] = []
                    
                    track_history[track_id].append((center_x, center_y))
                    
                    # Keep only last 30 positions for each track
                    if len(track_history[track_id]) > 30:
                        track_history[track_id].pop(0)
                    
                    # Check if object crossed the line (and hasn't been counted yet)
                    if track_id not in counted_ids:
                        if check_line_crossing(track_history[track_id], line_y, 
                                              tolerance=5, min_track_length=min_track_length):
                            counted_ids.add(track_id)
                            total_count += 1
                            print(f"✓ Object ID:{track_id} ({label}) crossed the line! Total count: {total_count}")
                    
                    # Choose color based on counting status
                    if track_id in counted_ids:
                        color = (0, 255, 0)  # Green - already counted
                        status = "COUNTED"
                    else:
                        color = (255, 0, 0)  # Blue - not counted yet
                        status = "TRACKING"
                    
                    # Draw bounding box
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), 
                                 color, 2)
                    
                    # Draw label with ID and status
                    text = f"ID:{track_id} {label} {conf:.2f}"
                    status_text = f"{status}"
                    
                    # Main label background and text
                    (text_w, text_h), _ = cv2.getTextSize(text, 
                                                           cv2.FONT_HERSHEY_SIMPLEX, 
                                                           0.5, 2)
                    cv2.rectangle(frame, (int(x1), int(y1) - text_h - 5), 
                                 (int(x1) + text_w, int(y1)), color, -1)
                    cv2.putText(frame, text, (int(x1), int(y1) - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                    
                    # Status text
                    (status_w, status_h), _ = cv2.getTextSize(status_text,
                                                               cv2.FONT_HERSHEY_SIMPLEX,
                                                               0.4, 1)
                    cv2.rectangle(frame, (int(x1), int(y2)), 
                                 (int(x1) + status_w + 5, int(y2) + status_h + 5), 
                                 color, -1)
                    cv2.putText(frame, status_text, (int(x1) + 2, int(y2) + status_h), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                    
                    # Draw tracking trail
                    if len(track_history[track_id]) > 1:
                        points = np.array(track_history[track_id], dtype=np.int32)
                        for i in range(len(points) - 1):
                            # Fade effect - older points are more transparent
                            thickness = max(1, int(2 * (i + 1) / len(points)))
                            cv2.line(frame, tuple(points[i]), tuple(points[i + 1]), 
                                   color, thickness)
                        
                        # Draw center point
                        cv2.circle(frame, (int(center_x), int(center_y)), 4, color, -1)
            
            # Display information panel
            info_bg_height = 140
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (450, info_bg_height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            
            active_tracks = len(results.boxes.id) if results.boxes.id is not None else 0
            
            info_text = [
                f"Frame: {frame_count}/{total_frames}",
                f"Tracker: ByteTrack",
                f"Active Tracks: {active_tracks}",
                f"Objects Counted: {total_count}",
                f"Direction: Top -> Bottom"
            ]
            
            y_offset = 22
            for i, text in enumerate(info_text):
                cv2.putText(frame, text, (10, y_offset + i*24), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Write frame
            if out:
                out.write(frame)
            
            # Display frame
            cv2.imshow('YOLO ByteTrack Object Counting', frame)
            
            # Press 'q' to quit, 'p' to pause, 'r' to reset counter
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                cv2.waitKey(-1)
            elif key == ord('r'):
                counted_ids.clear()
                total_count = 0
                print("Counter reset!")
            
            # Progress update
            if frame_count % 30 == 0:
                print(f"Processed {frame_count}/{total_frames} frames "
                      f"({100*frame_count/total_frames:.1f}%) - "
                      f"Count: {total_count}")
    
    finally:
        # Cleanup
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()
        
        print(f"\n{'='*60}")
        print(f"Processing complete!")
        print(f"Total frames processed: {frame_count}")
        print(f"Total objects counted: {total_count}")
        print(f"Unique tracks detected: {len(track_history)}")
        print(f"Tracker used: ByteTrack")
        print(f"{'='*60}")
        if output_path:
            print(f"Output saved to: {output_path}")

# Example usage
if __name__ == "__main__":
    # Configuration
    MODEL_PATH = "best_model.pt"  # Path to your trained YOLO model
    VIDEO_PATH = "inputs/test_vid_4.mp4"  # Path to input video
    OUTPUT_PATH = None #"outputs/test_vid_3.mp4"  # Path to save output (set to None to disable)
    
    # Region of interest (x1%, y1%, x2%, y2%)
    # The counting line will be at the vertical center of this region
    REGION = (33, 10, 66, 50)
    
    # Detection and tracking parameters
    CONF_THRESHOLD = 0.65  # Confidence threshold for detections
    IOU_THRESHOLD = 0.4   # IoU threshold for filtering overlaps (lower = more aggressive filtering)
    MIN_TRACK_LENGTH = 2  # Minimum frames tracked before counting (prevents false positives)
    
    # Run inference
    run_inference(
        model_path=MODEL_PATH,
        video_path=VIDEO_PATH,
        output_path=OUTPUT_PATH,
        region=REGION,
        conf_threshold=CONF_THRESHOLD,
        iou_threshold=IOU_THRESHOLD,
        min_track_length=MIN_TRACK_LENGTH
    )