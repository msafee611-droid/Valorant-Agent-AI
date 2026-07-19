import cv2
import numpy as np
import tensorflow as tf
import os

# --- 1. SETUP ---
MODEL_PATH = 'valorant_final_brain.keras'
DATA_PATH = r"C:\Users\Dell\AppData\Local\Programs\Python\Python312\agent_iconset"

# Load the model
model = tf.keras.models.load_model(MODEL_PATH)

# Sync Agent Names (Folders only)
class_names = sorted([
    f for f in os.listdir(DATA_PATH)
    if os.path.isdir(os.path.join(DATA_PATH, f))
])


def test_single_image(image_path):
    if not os.path.exists(image_path):
        print(f"Error: Could not find image at {image_path}")
        return

    # 2. LOAD AND PREPROCESS
    # Load image using OpenCV
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print("Error: Image file is corrupted or unreadable.")
        return

    # Convert BGR to RGB (AI expects RGB)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Resize to 224x224
    img_resized = cv2.resize(img_rgb, (224, 224))

    # Normalize (Match the 1/255 scale used in training)
    img_array = img_resized.astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # 3. PREDICT
    preds = model.predict(img_array, verbose=0)
    idx = np.argmax(preds[0])
    confidence = preds[0][idx] * 100

    # 4. OUTPUT
    print("-" * 30)
    print(f"FILE: {os.path.basename(image_path)}")
    print(f"PREDICTION: {class_names[idx]}")
    print(f"CONFIDENCE: {confidence:.2f}%")
    print("-" * 30)

    # Show the image so you can see what it's looking at
    cv2.putText(img_bgr, f"{class_names[idx]} ({confidence:.1f}%)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow('Test Result', img_bgr)
    cv2.waitKey(0)  # Press any key to close the window
    cv2.destroyAllWindows()


# --- RUN IT ---
# Change this path to a picture of an agent icon on your PC
test_image = r"C:\Users\Dell\Desktop\images.jfif"
test_single_image(test_image)