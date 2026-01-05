import torch
from PIL import Image
from torchvision import transforms
from model import GestureCNN

IMG_PATH = r"C:\Users\Admin\Downloads\archive (2).zip\leapGestRecog\00"  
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

try:
    model = GestureCNN(num_classes=len(CLASS_MAP))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()  
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

try:
    img = Image.open(IMG_PATH)
except FileNotFoundError:
    print(f"Error: Image not found at {IMG_PATH}")
    print("Please make sure the image exists and the path is correct.")
    exit()
    
img_tensor = transform(img).unsqueeze(0).to(device)

print("Running inference...")
with torch.no_grad():
    prediction = model(img_tensor)
    
    predicted_index = prediction.argmax().item()
    
    predicted_gesture = IDX_TO_CLASS.get(predicted_index, "Unknown")

print("\n--- Prediction ---")
print(f"Predicted Index: {predicted_index}")
print(f"Predicted Gesture: {predicted_gesture}")