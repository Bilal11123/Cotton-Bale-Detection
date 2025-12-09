import cv2
import os
from ultralytics import YOLO

model = YOLO("best_model.pt")

def plot_img(img_path: str):
    img = cv2.imread(img_path)
    if img is None:
        print("Image path incorrect!")
        return
    
    results = model(img)
    annotated_img = results[0].plot()

    annotated_img = cv2.resize(annotated_img, (1080, 600))
    cv2.imshow("YOLO Detection", annotated_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def plot_img_dir(img_dir: str):

    IMAGE_DIR = img_dir       # <--- CHANGE THIS

    # Supported image types
    img_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

    # Get sorted list of images
    image_files = sorted([
        f for f in os.listdir(IMAGE_DIR)
        if f.lower().endswith(img_extensions)
    ])

    if not image_files:
        print("No image files found in the directory.")
        exit()

    # ------------------------------
    # Iterate through images
    # ------------------------------

    for img_name in image_files:
        img_path = os.path.join(IMAGE_DIR, img_name)
        print(f"Processing: {img_name}")

        # Run YOLO prediction
        results = model(img_path, conf=0.5)

        # Results contain annotated images; display the first one
        annotated_frame = results[0].plot()
        annotated_frame = cv2.resize(annotated_frame, (1080, 600))
        cv2.imshow("YOLO Detection", annotated_frame)

        # Wait for any key to continue OR ESC to exit
        key = cv2.waitKey(0)
        if key == 27:  # ESC key
            break

    cv2.destroyAllWindows()


plot_img_dir("inputs/Images/official")