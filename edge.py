# import cv2
# import numpy as np
# from ultralytics import YOLO

# class CottonBaleDetector:
#     def __init__(self, model_path):
#         """Initialize with trained YOLO model path"""
#         self.model = YOLO(model_path)
    
#     def detect_and_process(self, image_path, conf_threshold=0.5):
#         """
#         Detect cotton bales and apply edge detection + contour finding
        
#         Args:
#             image_path: Path to input image
#             conf_threshold: Confidence threshold for YOLO detection
        
#         Returns:
#             results_img: Image with visualizations
#             detections: List of detection data
#         """
#         # Load image
#         img = cv2.imread(image_path)
#         if img is None:
#             raise ValueError(f"Could not load image from {image_path}")
        
#         results_img = img.copy()
#         detections = []
        
#         # Run YOLO detection
#         results = self.model(img, conf=conf_threshold)
        
#         # Process each detection
#         for result in results:
#             boxes = result.boxes
            
#             for box in boxes:
#                 # Get bounding box coordinates
#                 x1, y1, x2, y2 = map(int, box.xyxy[0])
#                 conf = float(box.conf[0])
#                 cls = int(box.cls[0])
                
#                 # Extract ROI (Region of Interest)
#                 roi = img[y1:y2, x1:x2]
                
#                 # Apply edge detection and contour finding
#                 edges, contours = self.process_roi(roi)
                
#                 # Draw bounding box
#                 cv2.rectangle(results_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
#                 # Draw contours on the ROI in the result image
#                 for cnt in contours:
#                     # Offset contours to original image coordinates
#                     cnt_offset = cnt + np.array([x1, y1])
#                     cv2.drawContours(results_img, [cnt_offset], -1, (0, 0, 255), 2)
                
#                 # Add label
#                 label = f'Bale {conf:.2f}'
#                 cv2.putText(results_img, label, (x1, y1-10),
#                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
#                 # Store detection info
#                 detections.append({
#                     'bbox': (x1, y1, x2, y2),
#                     'confidence': conf,
#                     'class': cls,
#                     'num_contours': len(contours),
#                     'contours': contours
#                 })
        
#         return results_img, detections
    
#     def process_roi(self, roi):
#         """
#         Apply edge detection and find contours in ROI
        
#         Args:
#             roi: Region of interest (cropped image)
        
#         Returns:
#             edges: Edge detection result
#             contours: List of contours found
#         """
#         # Convert to grayscale
#         gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
#         # Apply Gaussian blur to reduce noise
#         blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
#         # Apply Canny edge detection
#         edges = cv2.Canny(blurred, 50, 150)
        
#         # Find contours
#         contours, hierarchy = cv2.findContours(
#             edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
#         )
        
#         # Filter small contours (noise)
#         min_area = 100
#         contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]
        
#         return edges, contours
    
#     def visualize_edges(self, image_path, conf_threshold=0.5):
#         """
#         Create separate visualization showing edges for each detection
        
#         Returns:
#             edge_visualization: Image showing edge maps
#         """
#         img = cv2.imread(image_path)
#         results = self.model(img, conf=conf_threshold)
        
#         edge_images = []
        
#         for result in results:
#             boxes = result.boxes
            
#             for box in boxes:
#                 x1, y1, x2, y2 = map(int, box.xyxy[0])
#                 roi = img[y1:y2, x1:x2]
                
#                 edges, _ = self.process_roi(roi)
#                 edge_images.append(edges)
        
#         return edge_images


# # Example usage
# if __name__ == "__main__":
#     # Initialize detector with your trained model
#     detector = CottonBaleDetector('best_model.pt')
    
#     # Process image
#     result_img, detections = detector.detect_and_process(
#         'inputs\Images\official\Screenshot 2025-12-08 122531.png',
#         conf_threshold=0.5
#     )
    
#     # Display results
#     result_img = cv2.resize(result_img, (1080, 600))
#     cv2.imshow('Cotton Bale Detection with Contours', result_img)
#     cv2.waitKey(0)
#     cv2.destroyAllWindows()
    
#     # Save result
#     cv2.imwrite('result_with_contours.jpg', result_img)
    
#     # Print detection information
#     for i, det in enumerate(detections):
#         print(f"Bale {i+1}:")
#         print(f"  Confidence: {det['confidence']:.2f}")
#         print(f"  Bounding Box: {det['bbox']}")
#         print(f"  Number of Contours: {det['num_contours']}")
#         print()

import cv2
import cv2
import numpy as np

def detect_rectangles(image_path):
    # Load the image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image from {image_path}")
        return

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Perform Canny edge detection
    edges = cv2.Canny(blurred, 50, 150)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Create a copy of the original image to draw on
    output_image = image.copy()

    # Iterate through detected contours
    for contour in contours:
        # Approximate the contour to a polygon
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)

        # If the approximated contour has 4 vertices, it might be a rectangle
        if len(approx) == 4:
            # Calculate the bounding rectangle
            x, y, w, h = cv2.boundingRect(approx)

            # Calculate aspect ratio to distinguish squares from rectangles (optional)
            aspect_ratio = float(w) / h
            # A common threshold for aspect ratio to consider it a rectangle can be, for example, between 0.5 and 2.0
            # You might need to adjust this based on your specific use case.
            if 1.5 < aspect_ratio < 5.0: # Example range for aspect ratio
                # Draw the rectangle
                cv2.rectangle(output_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(output_image, "Rectangle", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Display the result
    output_image = cv2.resize(output_image, (1080, 600))
    cv2.imshow("Detected Rectangles", output_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Example usage:
# Replace 'your_image.jpg' with the path to your image file
detect_rectangles('inputs\Images\official\Screenshot 2025-12-08 122531.png')

# Load an image
img = cv2.imread('inputs\Images\official\Screenshot 2025-12-08 122531.png', 0) # Load in grayscale

# Apply Canny edge detection
edges = cv2.Canny(img, 50, 150) # Adjust thresholds as needed

# Display the original and edge-detected images
img = cv2.resize(img, (1080, 600))
edges = cv2.resize(edges, (1080, 600))
cv2.imshow('Original Image', img)
cv2.imshow('Canny Edges', edges)
cv2.waitKey(0)
cv2.destroyAllWindows()