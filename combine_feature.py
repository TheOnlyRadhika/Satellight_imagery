import pandas as pd
import numpy as np

# Load your preprocessed tabular data

train_tabular = pd.read_csv('data/train_preprocessed.csv')  # Your existing features
test_tabular = pd.read_csv('data/test_preprocessed.csv')

# Load image features
train_img_features = np.load('data/features/train_img_features.npy')
test_img_features = np.load('data/features/test_img_features.npy')

# Convert image features to DataFrame
img_cols = [f'img_feat_{i}' for i in range(2048)]
train_img_df = pd.DataFrame(train_img_features, columns=img_cols)
test_img_df = pd.DataFrame(test_img_features, columns=img_cols)

# Combine: tabular + image features
train_combined = pd.concat([train_tabular, train_img_df], axis=1)
test_combined = pd.concat([test_tabular, test_img_df], axis=1)

# Save combined features
train_combined.to_csv('data/train_multimodal.csv', index=False)
test_combined.to_csv('data/test_multimodal.csv', index=False)

print(f"pyt Combined features created!")
print(f"Train shape: {train_combined.shape}")
print(f"Test shape: {test_combined.shape}")
print(f"Total features: {train_combined.shape[1]}")