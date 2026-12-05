import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

# -------------------------------------------------------------
# 1. REBUILD THE EXACT MODEL SKELETON
# -------------------------------------------------------------
# We must build the exact same ResNet-18 + 2-class head structure
# before loading our saved weights into it.
model = models.resnet18(weights=None)
model.fc = nn.Linear(in_features=model.fc.in_features, out_features=2)

# Load your trained weights from disk
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.load_state_dict(torch.load("cat_dog_resnet18.pth", map_location=device))
model = model.to(device)
model.eval()  # CRITICAL: Switch to evaluation mode!

# -------------------------------------------------------------
# 2. PREPARE THE IMAGE ASSEMBLY LINE (TRANSFORMS)
# -------------------------------------------------------------
# Must match the exact normalization used during training
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------------------------------------------------------------
# 3. SINGLE-IMAGE PREDICTION FUNCTION
# -------------------------------------------------------------
class_names = ["Cat", "Dog"]  # 0 = Cat, 1 = Dog (alphabetical from ImageFolder)

def predict_image(image_path):
    # Open the image and ensure 3 RGB channels (handles PNG transparency if any)
    image = Image.open(image_path).convert("RGB")
    
    # Apply transforms -> shape becomes [3, 224, 224]
    # .unsqueeze(0) adds the fake batch dimension -> [1, 3, 224, 224]
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        
        # Convert raw logits (e.g., [3.8, -2.1]) into percentages (0% to 100%)
        probabilities = F.softmax(outputs, dim=1)[0]
        
        # Get the highest score and its index
        confidence, predicted_idx = torch.max(probabilities, 0)
        
    prediction = class_names[predicted_idx.item()]
    conf_percent = confidence.item() * 100
    
    print("-" * 40)
    print(f"Image Analyzed : {image_path}")
    print(f"Prediction     : {prediction.upper()}")
    print(f"Confidence     : {conf_percent:.2f}%")
    print("-" * 40)

# -------------------------------------------------------------
# 4. TEST IT ON YOUR OWN PHOTO!
# -------------------------------------------------------------
# Download any cat or dog image, save it in this folder as 'test.jpg', and run!
predict_image("test.jpg")