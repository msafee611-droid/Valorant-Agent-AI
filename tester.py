import cv2
import numpy as np
import tensorflow as tf
import os


MODEL_PATH = 'valorant_final_brain.keras'
DATA_PATH = r"NULL" #ADD DATASET FOLDER HERE

model = tf.keras.models.load_model(MODEL_PATH)


class_names = sorted([
    f for f in os.listdir(DATA_PATH)
    if os.path.isdir(os.path.join(DATA_PATH, f))
])


def test_single_image(image_path):
    if not os.path.exists(image_path):
        print(f"Error: Could not find image at {image_path}")
        return


    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print("Error: Image file is corrupted or unreadable.")
        return


    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    img_resized = cv2.resize(img_rgb, (224, 224))

    img_array = img_resized.astype('float32')
    img_array = (img_array / 127.5) - 1
    img_array = np.expand_dims(img_array, axis=0)

    #predict
    preds = model.predict(img_array, verbose=0)
    idx = np.argmax(preds[0])
    confidence = preds[0][idx] * 100


    print("-" * 30)
    print(f"FILE: {os.path.basename(image_path)}")
    print(f"PREDICTION: {class_names[idx]}")
    print(f"CONFIDENCE: {confidence:.2f}%")
    print("-" * 30)


    cv2.putText(img_bgr, f"{class_names[idx]} ({confidence:.1f}%)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow('Test Result', img_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


#ADD ANY IMAGE HERE
test_image = r"NULL"
test_single_image(test_image)