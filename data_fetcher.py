import os
import requests
import pandas as pd
import time

# ================================
# CONFIG
# ================================
DATA_PATH = "Data/train.xlsx"
IMAGE_DIR = "Data/images/train"
IMAGE_SIZE = 224        # 224x224 for CNN
ZOOM_DELTA = 0.002      # controls zoom level

os.makedirs(IMAGE_DIR, exist_ok=True)

# ================================
# LOAD DATA
# ================================
df = pd.read_excel(DATA_PATH)

# ================================
# ESRI BASE URL
# ================================
ESRI_URL = (
    "https://services.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/export"
)

# ================================
# DOWNLOAD IMAGES
# ================================
for idx, row in df.iterrows():
    lat = row["lat"]
    lon = row["long"]

    # Bounding box
    xmin = lon - ZOOM_DELTA
    ymin = lat - ZOOM_DELTA
    xmax = lon + ZOOM_DELTA
    ymax = lat + ZOOM_DELTA

    params = {
        "bbox": f"{xmin},{ymin},{xmax},{ymax}",
        "bboxSR": 4326,
        "imageSR": 4326,
        "size": f"{IMAGE_SIZE},{IMAGE_SIZE}",
        "format": "png",
        "f": "image"
    }

    img_path = os.path.join(IMAGE_DIR, f"{idx}.png")

    # Skip if already downloaded
    if os.path.exists(img_path):
        continue

    try:
        response = requests.get(ESRI_URL, params=params, timeout=10)

        if response.status_code == 200:
            with open(img_path, "wb") as f:
                f.write(response.content)
            print(f"Downloaded: {img_path}")
        else:
            print(f"Failed at index {idx}")

        time.sleep(0.2)  
    except Exception as e:
        print(f"Error at index {idx}: {e}")
