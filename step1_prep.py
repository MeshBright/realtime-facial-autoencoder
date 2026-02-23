import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# --- CONFIGURATION ---
# We use 128x128 because it's small enough for your CPU to process instantly
IMG_SIZE = 256
DATA_DIR = 'my_images' 

def load_data():
    clean_data = []
    # Verify folder exists
    if not os.path.exists(DATA_DIR):
        print(f"Error: Folder '{DATA_DIR}' not found. Please create it and add photos.")
        return np.array([])

    files = os.listdir(DATA_DIR)
    print(f"Found {len(files)} images. Loading...")

    for img_name in files:
        try:
            path = os.path.join(DATA_DIR, img_name)
            
            # 1. Read Image in Grayscale (Simplifies the problem)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            
            # 2. Resize to 128x128 (Standardizes input)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            
            # 3. Normalize (0-255 -> 0.0-1.0)
            # This is CRITICAL for Neural Networks to converge
            img = img.astype('float32') / 255.0
            clean_data.append(img)
        except Exception as e:
            pass

    return np.array(clean_data)

def add_noise(images):
    # This function "ruins" the image so the AI has something to fix
    noise_factor = np.random.uniform(0.05, 0.35)
    noisy_images = images + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=images.shape) 
    return np.clip(noisy_images, 0., 1.)

# --- EXECUTION ---
clean_images = load_data()

if len(clean_images) > 0:
    noisy_images = add_noise(clean_images)
    print(f"Data Loaded! Shape: {clean_images.shape}")
    
    # VISUALIZATION
    # This proves your OpenCV and Matplotlib are working
    idx = 0 # Check the first image
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.title("Original (Target)")
    plt.imshow(clean_images[idx], cmap='gray')
    
    plt.subplot(1, 2, 2)
    plt.title("Noisy Input (What AI sees)")
    plt.imshow(noisy_images[idx], cmap='gray')
    
    plt.show()
else:
    print("No images loaded. Check your folder path!")