import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import matplotlib.pyplot as plt
import os

# --- IMPORT FROM STEP 1 ---
# This ensures we use the EXACT same data loading logic
try:
    from step1_prep import load_data, add_noise, IMG_SIZE
except ImportError:
    print("Error: Could not find 'step1_prep.py'. Make sure it is in the same folder!")
    exit()

# --- HARDWARE CONFIGURATION (CRITICAL FOR MX450) ---
# This prevents "Out of Memory" errors on your 2GB GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU Detected: {len(gpus)} (Memory Growth Enabled)")
    except RuntimeError as e:
        print(e)
else:
    print("⚠️ No GPU detected. Training will run on CPU (slower but works).")

# --- 1. PREPARE DATA ---
print("\n--- Loading & Processing Data ---")
clean_images = load_data()

if len(clean_images) == 0:
    print("❌ No images found! Run step1_prep.py to fix your data.")
    exit()

# Create the "Problem" (Noisy Images)
noisy_images = add_noise(clean_images)

# Reshape for the Neural Network (Batch, Height, Width, Channels)
# We need to add the '1' at the end to tell Keras this is Grayscale
clean_images = clean_images.reshape(len(clean_images), IMG_SIZE, IMG_SIZE, 1)
noisy_images = noisy_images.reshape(len(noisy_images), IMG_SIZE, IMG_SIZE, 1)

# Split into Training (80%) and Testing (20%)
# We use a simple slice since the dataset is small
split_idx = int(len(clean_images) * 0.8)
x_train_noisy = noisy_images[:split_idx]
x_train_clean = clean_images[:split_idx]
x_test_noisy = noisy_images[split_idx:]
x_test_clean = clean_images[split_idx:]

print(f"Training Samples: {len(x_train_noisy)}")
print(f"Testing Samples:  {len(x_test_noisy)}")

# --- 2. BUILD THE MODEL (Convolutional Autoencoder) ---
def build_autoencoder():
    input_img = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1))

    # --- ENCODER (Compress & Extract Features) ---
    # 128x128 -> 64x64
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(input_img)
    x = layers.MaxPooling2D((2, 2), padding='same')(x) 
    
    # 64x64 -> 32x32
    x = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2), padding='same')(x) 
    
    # Bottleneck (The latent space)
    encoded = layers.Conv2D(8, (3, 3), activation='relu', padding='same')(x)

    # --- DECODER (Reconstruct & Denoise) ---
    # 32x32 -> 64x64
    x = layers.Conv2D(8, (3, 3), activation='relu', padding='same')(encoded)
    x = layers.UpSampling2D((2, 2))(x) 
    
    # 64x64 -> 128x128
    x = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(x)
    x = layers.UpSampling2D((2, 2))(x) 
    
    # Output Layer: Sigmoid forces pixels to be between 0.0 and 1.0
    decoded = layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same')(x)

    # Combine into a model
    autoencoder = models.Model(input_img, decoded)
    return autoencoder

model = build_autoencoder()
model.compile(optimizer='adam', loss='binary_crossentropy')

# Print architecture table
model.summary()

# --- 3. TRAIN ---
print("\n--- Starting Training ---")
# Checkpoint: Save the best model only
checkpoint = callbacks.ModelCheckpoint(
    'best_denoiser.h5', 
    monitor='val_loss', 
    save_best_only=True, 
    verbose=1
)

# Early Stopping: Stop if it stops learning (saves time)
early_stop = callbacks.EarlyStopping(
    monitor='val_loss', 
    patience=10, 
    restore_best_weights=True
)

history = model.fit(
    x_train_noisy, x_train_clean,
    epochs=100,              # Give it plenty of time (it stops early if done)
    batch_size=8,            # Keep small for MX450 VRAM
    shuffle=True,
    validation_data=(x_test_noisy, x_test_clean),
    callbacks=[checkpoint, early_stop]
)

print("✅ Training Complete!")

# --- 4. TEST & VISUALIZE ---
# Load the absolute best version of the model
model.load_weights('best_denoiser.h5')

# Pick 3 random images from the test set
num_test = 3
indices = np.random.choice(len(x_test_noisy), num_test, replace=False) if len(x_test_noisy) >= num_test else range(len(x_test_noisy))

# Run the AI
predictions = model.predict(x_test_noisy[indices])

plt.figure(figsize=(15, 5))
for i, idx in enumerate(indices):
    # Noisy Input
    ax = plt.subplot(3, num_test, i + 1)
    plt.imshow(x_test_noisy[idx].reshape(IMG_SIZE, IMG_SIZE), cmap='gray')
    plt.title("Noisy Input")
    plt.axis("off")

    # AI Output
    ax = plt.subplot(3, num_test, i + 1 + num_test)
    plt.imshow(predictions[i].reshape(IMG_SIZE, IMG_SIZE), cmap='gray')
    plt.title("AI Cleaned")
    plt.axis("off")

    # Ground Truth
    ax = plt.subplot(3, num_test, i + 1 + 2*num_test)
    plt.imshow(x_test_clean[idx].reshape(IMG_SIZE, IMG_SIZE), cmap='gray')
    plt.title("Original Target")
    plt.axis("off")

plt.tight_layout()
plt.show()

# Plot Loss Curve (Engineering Check)
plt.figure(figsize=(8, 4))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Learning Curve')
plt.ylabel('Loss (Error)')
plt.xlabel('Epoch')
plt.legend()
plt.show()