import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
from model import GestureCNN

MODEL_PATH = "gesture_cnn.pth"

CLASS_MAP = {
    '00': 0, '01': 1, '02': 2, '03': 3, '04': 4, 
    '05': 5, '06': 6, '07': 7, '08': 8, '09': 9
}
IDX_TO_CLASS = {v: k for k, v in CLASS_MAP.items()}

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model = GestureCNN(num_classes=len(CLASS_MAP))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()  
print("Model loaded successfully.")

cap = cv2.VideoCapture(0)  
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

roi_x1, roi_y1 = 300, 100
roi_x2, roi_y2 = 600, 400

print("\nStarting webcam feed. Place your gesture inside the green box.")
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    frame = cv2.flip(frame, 1)
    
    cv2.rectangle(frame, (roi_x1, roi_y1), (roi_x2, roi_y2), (0, 255, 0), 2)
    
    roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]

    pil_img = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
    
    img_tensor = transform(pil_img).unsqueeze(0).to(device)

    predicted_gesture = "..."
    try:
        with torch.no_grad():
            prediction = model(img_tensor)
            predicted_index = prediction.argmax().item()
            predicted_gesture = IDX_TO_CLASS.get(predicted_index, "Unknown")
            


    except Exception as e:
        print(f"Inference error: {e}")
        pass

    cv2.putText(
        frame, 
        f"Prediction: {predicted_gesture}", 
        (10, 50),  
        cv2.FONT_HERSHEY_SIMPLEX, 
        1,         
        (255, 255, 255), 
        2          
    )

    cv2.imshow("Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Webcam feed closed.")