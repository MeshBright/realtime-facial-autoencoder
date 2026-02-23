import cv2
import numpy as np
import tensorflow as tf

# --- HARDWARE SETUP ---
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# --- CONFIGURATION ---
IMG_SIZE = 256
MODEL_PATH = 'best_denoiser.h5'
WINDOW_NAME = 'Denoising AI - Test Bench'

print("Loading brain...")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded!")
except:
    print("❌ Error: Could not load model.")
    exit()

cap = cv2.VideoCapture(0)
cv2.namedWindow(WINDOW_NAME)

# Default Mode
current_noise = 0.1
mode_name = "Low Noise (Sharpness Test)"

print("\n--- CONTROLS ---")
print("Press '1': Low Noise (0.05) - Test Sharpness")
print("Press '2': High Noise (0.35) - Test Robustness")
print("Press '3': Random Noise       - Test Real-world")
print("Press 'q': Quit\n")

while True:
    ret, frame = cap.read()
    if not ret: break

    # 1. Preprocessing
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small_frame = cv2.resize(gray_frame, (IMG_SIZE, IMG_SIZE))
    norm_frame = small_frame.astype('float32') / 255.0
    
    # 2. Apply Noise based on Selected Mode
    if mode_name == "Random Mode":
        noise_level = np.random.uniform(0.05, 0.35)
    else:
        noise_level = current_noise

    noisy_frame = norm_frame + noise_level * np.random.normal(loc=0.0, scale=1.0, size=norm_frame.shape)
    noisy_frame = np.clip(noisy_frame, 0., 1.)

    # 3. AI Inference
    input_tensor = noisy_frame.reshape(1, IMG_SIZE, IMG_SIZE, 1)
    prediction = model(input_tensor, training=False)
    clean_frame = prediction.numpy()[0].reshape(IMG_SIZE, IMG_SIZE)
    
    # 4. Visualization
    display_size = 400
    noisy_display = (noisy_frame * 255).astype('uint8')
    clean_display = (clean_frame * 255).astype('uint8')
    
    noisy_big = cv2.resize(noisy_display, (display_size, display_size))
    clean_big = cv2.resize(clean_display, (display_size, display_size))
    
    combined = np.hstack((noisy_big, clean_big))
    
    # Overlay Info
    cv2.putText(combined, f"Mode: {mode_name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(combined, f"Noise Lvl: {noise_level:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(combined, "AI Output", (display_size + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow(WINDOW_NAME, combined)

    # 5. Controls
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q'):
        break
    elif key == ord('1'):
        current_noise = 0.05
        mode_name = "Low Noise (Sharpness)"
    elif key == ord('2'):
        current_noise = 0.35
        mode_name = "High Noise (Stress)"
    elif key == ord('3'):
        mode_name = "Random Mode"
    
    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()