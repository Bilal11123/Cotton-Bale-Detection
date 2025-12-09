from ultralytics import YOLO
import torch
import torch.nn as nn
import cv2
import numpy as np

# Load YOLOv8 model
model = YOLO('best_model.pt')
video_path = 'inputs/test_vid_7_2.mp4'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print(f"Error: Could not open video {video_path}")
frames = []
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frames.append(frame)
cap.release()

# Define your LSTM model
class ActionLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(ActionLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)
    
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def prepare_lstm_inputs(yolo_outputs, max_detections=5):
    sequence_features = []
    
    for result_list in yolo_outputs:
        result = result_list[0] if isinstance(result_list, list) else result_list
        
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            
            num_dets = min(len(boxes), max_detections)
            frame_features = []
            
            for i in range(num_dets):
                x1, y1, x2, y2 = boxes[i]
                w = x2 - x1
                h = y2 - y1
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                
                detection_features = [cx, cy, w, h, confidences[i], classes[i]]
                frame_features.extend(detection_features)
            
            features_per_detection = 6
            while len(frame_features) < max_detections * features_per_detection:
                frame_features.append(0.0)
                
        else:
            features_per_detection = 6
            frame_features = [0.0] * (max_detections * features_per_detection)
        
        sequence_features.append(frame_features)
    
    lstm_input = torch.tensor(sequence_features, dtype=torch.float32).unsqueeze(0)
    return lstm_input

# ============================================================================
# DEFINE YOUR ACTION CLASSES
# ============================================================================
# For cotton bale detection, your actions might be:
action_classes = {
    0: 'loading',
    1: 'unloading',
    2: 'stacking',
    3: 'moving',
    4: 'idle',
    5: 'quality_check',
    6: 'weighing',
    7: 'storing',
    8: 'retrieving',
    9: 'other'
}

# Calculate input size
max_detections = 5
features_per_detection = 6
input_size = max_detections * features_per_detection

# LSTM parameters
hidden_size = 512
num_layers = 2
num_classes = len(action_classes)  # 10 classes

action_lstm = ActionLSTM(input_size, hidden_size, num_layers, num_classes)

# ============================================================================
# USAGE 1: INFERENCE (Using a trained model)
# ============================================================================
def use_trained_model(model_path='action_lstm_weights.pth'):
    """Load trained weights and make predictions"""
    
    # Load trained weights
    action_lstm.load_state_dict(torch.load(model_path))
    action_lstm.eval()
    
    print(f"Processing {len(frames)} frames...")
    yolo_outputs = [model(frame) for frame in frames]
    
    print("Preparing LSTM inputs...")
    lstm_inputs = prepare_lstm_inputs(yolo_outputs, max_detections=max_detections)
    
    print(f"LSTM input shape: {lstm_inputs.shape}")
    
    # Make prediction
    with torch.no_grad():
        lstm_outputs = action_lstm(lstm_inputs)
        probabilities = torch.softmax(lstm_outputs, dim=1)
        predicted_action_id = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0, predicted_action_id].item()
    
    # Get predicted action name
    predicted_action = action_classes[predicted_action_id]
    
    print("\n" + "="*50)
    print("PREDICTION RESULTS")
    print("="*50)
    print(f"Predicted Action: {predicted_action}")
    print(f"Confidence: {confidence:.2%}")
    print("\nAll Action Probabilities:")
    for action_id, prob in enumerate(probabilities[0]):
        print(f"  {action_classes[action_id]:20s}: {prob.item():.2%}")
    
    return predicted_action, confidence, probabilities

# ============================================================================
# USAGE 2: REAL-TIME INFERENCE
# ============================================================================
def real_time_inference(video_path, window_size=30):
    """Process video in real-time with sliding window"""
    
    action_lstm.eval()
    cap = cv2.VideoCapture(video_path)
    
    frame_buffer = []
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_buffer.append(frame)
        frame_count += 1
        
        # Process every window_size frames
        if len(frame_buffer) >= window_size:
            # Get YOLO detections
            yolo_outputs = [model(f, verbose=False) for f in frame_buffer]
            
            # Prepare LSTM input
            lstm_inputs = prepare_lstm_inputs(yolo_outputs, max_detections=max_detections)
            
            # Predict action
            with torch.no_grad():
                outputs = action_lstm(lstm_inputs)
                probabilities = torch.softmax(outputs, dim=1)
                predicted_id = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0, predicted_id].item()
            
            predicted_action = action_classes[predicted_id]
            
            # Display on frame
            display_frame = frame_buffer[-1].copy()
            text = f"{predicted_action}: {confidence:.2%}"
            cv2.putText(display_frame, text, (10, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            display_frame = cv2.resize(display_frame, (1080,600))
            cv2.imshow('Action Recognition', display_frame)
            
            # Slide window (keep last 50% of frames for overlap)
            frame_buffer = frame_buffer[window_size//2:]
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    cap.release()
    cv2.destroyAllWindows()

# ============================================================================
# USAGE 3: TRAINING THE MODEL
# ============================================================================
def train_model(train_videos, train_labels, epochs=50):
    """Train the LSTM model on labeled video data"""
    
    optimizer = torch.optim.Adam(action_lstm.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    action_lstm.train()
    
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        
        for video_path, label in zip(train_videos, train_labels):
            # Load video frames
            cap = cv2.VideoCapture(video_path)
            frames = []
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)
            cap.release()
            
            # Get YOLO detections
            yolo_outputs = [model(frame) for frame in frames]
            
            # Prepare LSTM input
            lstm_inputs = prepare_lstm_inputs(yolo_outputs, max_detections=max_detections)
            
            # Forward pass
            outputs = action_lstm(lstm_inputs)
            
            # Convert label to tensor
            label_tensor = torch.tensor([label], dtype=torch.long)
            
            # Calculate loss
            loss = criterion(outputs, label_tensor)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += 1
            correct += (predicted == label_tensor).sum().item()
        
        accuracy = 100 * correct / total
        avg_loss = total_loss / len(train_videos)
        
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%')
    
    # Save trained model
    torch.save(action_lstm.state_dict(), 'action_lstm_weights.pth')
    print("Model saved to action_lstm_weights.pth")

# ============================================================================
# USAGE 4: BATCH PROCESSING MULTIPLE VIDEOS
# ============================================================================
def batch_process_videos(video_paths):
    """Process multiple videos and return results"""
    
    action_lstm.eval()
    results = []
    
    for video_path in video_paths:
        print(f"\nProcessing: {video_path}")
        
        # Load video
        cap = cv2.VideoCapture(video_path)
        frames = []
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        
        # Process
        yolo_outputs = [model(frame) for frame in frames]
        lstm_inputs = prepare_lstm_inputs(yolo_outputs, max_detections=max_detections)
        
        with torch.no_grad():
            outputs = action_lstm(lstm_inputs)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_id = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0, predicted_id].item()
        
        results.append({
            'video': video_path,
            'action': action_classes[predicted_id],
            'confidence': confidence,
            'all_probabilities': probabilities[0].tolist()
        })
    
    return results

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

# Option 1: Use pre-trained model for inference
# use_trained_model('action_lstm_weights.pth')

# Option 2: Real-time processing
real_time_inference('inputs/test_vid_7.mp4', window_size=30)

# Option 3: Train the model (you need labeled data)
# train_videos = ['video1.mp4', 'video2.mp4', ...]
# train_labels = [0, 1, ...]  # Corresponding action class IDs
# train_model(train_videos, train_labels)

# Option 4: Batch process multiple videos
# video_list = ['video1.mp4', 'video2.mp4', 'video3.mp4']
# results = batch_process_videos(video_list)
# for result in results:
#     print(f"{result['video']}: {result['action']} ({result['confidence']:.2%})")

# For now, let's just do inference with random weights (untrained)
# print("\nRunning inference with untrained model (for demonstration)...")
# print("Note: Results will be random until you train the model!")
# print("\nProcessing video...")

# yolo_outputs = [model(frame, verbose=False) for frame in frames]
# lstm_inputs = prepare_lstm_inputs(yolo_outputs, max_detections=max_detections)

# action_lstm.eval()
# with torch.no_grad():
#     lstm_outputs = action_lstm(lstm_inputs)
#     probabilities = torch.softmax(lstm_outputs, dim=1)
#     predicted_action_id = torch.argmax(probabilities, dim=1).item()
#     confidence = probabilities[0, predicted_action_id].item()

# predicted_action = action_classes[predicted_action_id]

# print("\n" + "="*50)
# print("PREDICTION RESULTS (Untrained Model)")
# print("="*50)
# print(f"Predicted Action: {predicted_action}")
# print(f"Confidence: {confidence:.2%}")
# print("\nAll Action Probabilities:")
# for action_id, prob in enumerate(probabilities[0]):
#     print(f"  {action_classes[action_id]:20s}: {prob.item():.2%}")