import torch
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using: {device}")

# Load pretrained ResNet50 and remove classification head
model = models.resnet50(pretrained=True)
model = torch.nn.Sequential(*list(model.children())[:-1])  # Remove last layer
model = model.to(device)
model.eval()

# Image preprocessing (same as ImageNet training)
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def extract_features_from_image(img_path):
    """Extract 2048-dim feature vector from one image"""
    try:
        img = Image.open(img_path).convert('RGB')
        img_tensor = preprocess(img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            features = model(img_tensor)
        
        return features.cpu().numpy().flatten()
    except:
        return np.zeros(2048)  # Return zeros if image fails

# Load your data
df_train = pd.read_excel('data/train.xlsx')
df_test = pd.read_excel('data/test.xlsx')

# Extract features for training set
print("Extracting training features...")
train_features = []
for idx in tqdm(df_train.index):
    img_path = f"data/images/train_{idx}.png"
    features = extract_features_from_image(img_path)
    train_features.append(features)

train_features = np.array(train_features)

# Extract features for test set
print("Extracting test features...")
test_features = []
for idx in tqdm(df_test.index):
    img_path = f"data/images/test_{idx}.png"
    features = extract_features_from_image(img_path)
    test_features.append(features)

test_features = np.array(test_features)

# Save as numpy arrays
os.makedirs('data/features', exist_ok=True)
np.save('data/features/train_img_features.npy', train_features)
np.save('data/features/test_img_features.npy', test_features)

print(f"\n✅ Done!")
print(f"Train features shape: {train_features.shape}")
print(f"Test features shape: {test_features.shape}")