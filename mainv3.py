import cv2
import numpy as np
from ultralytics import YOLO
import argparse
from collections import defaultdict

class ObjectCounter:
    def __init__(self, model_path, conf_thresh=0.25, iou_thresh=0.45, 
                 region_coords=None, save_output=False, output_path='output.mp4'):
        """
        Initialize the object counter with YOLO and ByteTrack
        
        Args:
            model_path: Path to YOLO model weights
            conf_thresh: Confidence threshold for detection
            iou_thresh: IOU threshold for NMS
            region_coords: Dictionary with x1, y1, x2, y2 as percentages (0-100)
            save_output: Whether to save output video
            output_path: Path to save output video
        """
        self.model = YOLO(model_path)
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.save_output = save_output
        self.output_path = output_path
        
        # Default region coordinates (percentage)
        if region_coords is None:
            self.region_coords = {'x1': 33, 'y1': 20, 'x2': 80, 'y2': 60}
        else:
            self.region_coords = region_coords
        
        # Tracking data
        self.tracked_objects = {}  # track_id: {'crossed_line': None or '1/3' or '2/3', 'counted': False}
        self.count = 0
        
    def get_region_lines(self, frame_height, frame_width):
        """Calculate region boundaries and counting lines in pixel coordinates"""
        x1 = int(frame_width * self.region_coords['x1'] / 100)
        y1 = int(frame_height * self.region_coords['y1'] / 100)
        x2 = int(frame_width * self.region_coords['x2'] / 100)
        y2 = int(frame_height * self.region_coords['y2'] / 100)
        
        # Calculate 1/3 and 2/3 lines within the region
        region_height = y2 - y1
        line_1_3 = y1 + region_height // 3
        line_2_3 = y1 + 2 * region_height // 3
        
        return x1, y1, x2, y2, line_1_3, line_2_3
    
    def is_in_region(self, cx, cy, x1, y1, x2, y2):
        """Check if center point is within the counting region"""
        return x1 <= cx <= x2 and y1 <= cy <= y2
    
    def check_line_crossing(self, track_id, cy, line_1_3, line_2_3, prev_cy=None):
        """
        Check if object crossed 1/3 or 2/3 line (moving down)
        Returns True if object should be counted
        """
        if track_id not in self.tracked_objects:
            self.tracked_objects[track_id] = {
                'prev_cy': cy,
                'crossed_line': None,
                'counted': False
            }
            return False
        
        obj_data = self.tracked_objects[track_id]
        prev_cy = obj_data['prev_cy']
        
        # Check if already counted
        if obj_data['counted']:
            obj_data['prev_cy'] = cy
            return False
        
        # Check 1/3 line crossing (moving down)
        if prev_cy < line_1_3 <= cy and obj_data['crossed_line'] is None:
            obj_data['crossed_line'] = '1/3'
            obj_data['counted'] = True
            obj_data['prev_cy'] = cy
            return True
        
        # Check 2/3 line crossing (moving down)
        if prev_cy < line_2_3 <= cy and obj_data['crossed_line'] is None:
            obj_data['crossed_line'] = '2/3'
            obj_data['counted'] = True
            obj_data['prev_cy'] = cy
            return True
        
        obj_data['prev_cy'] = cy
        return False
    
    def draw_frame(self, frame, x1, y1, x2, y2, line_1_3, line_2_3, detections):
        """Draw counting region, lines, and detections on frame"""
        # Draw counting region
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw 1/3 line
        cv2.line(frame, (x1, line_1_3), (x2, line_1_3), (255, 0, 0), 2)
        cv2.putText(frame, '1/3', (x1 - 40, line_1_3), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        # Draw 2/3 line
        cv2.line(frame, (x1, line_2_3), (x2, line_2_3), (0, 0, 255), 2)
        cv2.putText(frame, '2/3', (x1 - 40, line_2_3), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Draw detections
        for det in detections:
            box = det['box']
            track_id = det['track_id']
            conf = det['conf']
            cls = det['class']
            
            # Draw bounding box
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (255, 255, 0), 2)
            
            # Draw label
            label = f'ID:{track_id} {cls} {conf:.2f}'
            cv2.putText(frame, label, (box[0], box[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            
            # Draw center point
            cx, cy = det['center']
            cv2.circle(frame, (cx, cy), 5, (0, 255, 255), -1)
        
        # Draw count
        cv2.putText(frame, f'Count: {self.count}', (50, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        
        return frame
    
    def process_video(self, video_path):
        """Process video and count objects"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return
        
        # Get video properties
        frame_width = 1080 # int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = 600 # int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        # Calculate region and lines
        x1, y1, x2, y2, line_1_3, line_2_3 = self.get_region_lines(frame_height, frame_width)
        
        # Setup video writer if saving
        writer = None
        if self.save_output:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(self.output_path, fourcc, fps, 
                                    (frame_width, frame_height))
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (1080, 600))
            frame_count += 1
            
            # Run YOLO with ByteTrack
            results = self.model.track(
                frame,
                conf=self.conf_thresh,
                iou=self.iou_thresh,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False
            )
            
            detections = []
            
            # Process detections
            if results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                confidences = results[0].boxes.conf.cpu().numpy()
                classes = results[0].boxes.cls.cpu().numpy().astype(int)
                
                for box, track_id, conf, cls in zip(boxes, track_ids, confidences, classes):
                    x1_box, y1_box, x2_box, y2_box = box.astype(int)
                    
                    # Calculate center
                    cx = (x1_box + x2_box) // 2
                    cy = (y1_box + y2_box) // 2
                    
                    # Check if in region
                    if self.is_in_region(cx, cy, x1, y1, x2, y2):
                        # Check line crossing
                        if self.check_line_crossing(track_id, cy, line_1_3, line_2_3):
                            self.count += 1
                            print(f"Object {track_id} counted! Total: {self.count}")
                        
                        detections.append({
                            'box': [x1_box, y1_box, x2_box, y2_box],
                            'track_id': track_id,
                            'conf': conf,
                            'class': self.model.names[cls],
                            'center': (cx, cy)
                        })
            
            # Draw frame
            frame = self.draw_frame(frame, x1, y1, x2, y2, line_1_3, line_2_3, detections)
            
            # Display frame
            cv2.imshow('Object Counter', frame)
            
            # Write frame
            if writer is not None:
                writer.write(frame)
            
            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        
        print(f"\nProcessing complete!")
        print(f"Total objects counted: {self.count}")
        if self.save_output:
            print(f"Output saved to: {self.output_path}")


def main():
    # parser = argparse.ArgumentParser(description='YOLO Object Counter with ByteTrack')
    # parser.add_argument('--model', type=str, required=True, 
    #                    help='Path to YOLO model weights')
    # parser.add_argument('--video', type=str, required=True,
    #                    help='Path to input video')
    # parser.add_argument('--conf', type=float, default=0.25,
    #                    help='Confidence threshold (default: 0.25)')
    # parser.add_argument('--iou', type=float, default=0.45,
    #                    help='IOU threshold for NMS (default: 0.45)')
    # parser.add_argument('--x1', type=float, default=33,
    #                    help='Region x1 coordinate in percentage (default: 33)')
    # parser.add_argument('--y1', type=float, default=20,
    #                    help='Region y1 coordinate in percentage (default: 20)')
    # parser.add_argument('--x2', type=float, default=80,
    #                    help='Region x2 coordinate in percentage (default: 80)')
    # parser.add_argument('--y2', type=float, default=60,
    #                    help='Region y2 coordinate in percentage (default: 60)')
    # parser.add_argument('--save', action='store_true',
    #                    help='Save output video')
    # parser.add_argument('--output', type=str, default='output.mp4',
    #                    help='Output video path (default: output.mp4)')
    
    # args = parser.parse_args()
    
    # Create region coordinates dictionary
    CONFIDENCE_THRESHOLD = 0.6
    IOU_THRESHOLD = 0.45
    MODEL_PATH = "best_model.pt"  # Path to your trained YOLO model


    # Video configuration
    VIDEO_PATH = "inputs/test_vid_7.mp4"  # Path to input video
    SAVE_OUTPUT = False  # Toggle to save output video
    OUTPUT_PATH = "outputs/test_vid_7_sahi.mp4"  # Path to save output (set to None to disable)

    # Counting region (normalized coordinates 0-1)
    REGION = {
        'x1': 33,
        'y1': 20,
        'x2': 80,
        'y2': 60
    }
    # Initialize counter
    counter = ObjectCounter(
        model_path=MODEL_PATH,
        conf_thresh=CONFIDENCE_THRESHOLD,
        iou_thresh=IOU_THRESHOLD,
        region_coords=REGION,
        save_output=SAVE_OUTPUT,
        output_path=OUTPUT_PATH
    )
    
    # Process video
    counter.process_video(VIDEO_PATH)


if __name__ == '__main__':
    main()