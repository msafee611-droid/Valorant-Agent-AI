import tensorflow as tf
from tensorflow.keras import layers, models

# --- 1. SETTINGS ---
DATA_PATH = r"C:\Users\Dell\AppData\Local\Programs\Python\Python312\agent_iconset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# --- 2. LOAD THE NEW CLEAN DATA ---
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_PATH,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode='rgb'
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_PATH,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode='rgb'
)

# --- 3. BUILD THE "PRO" MODEL ---
base_model = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
base_model.trainable = False

model = models.Sequential([
    layers.Rescaling(1./127.5, offset=-1),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(len(train_ds.class_names), activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# --- 4. TRAIN ---
print("\nStarting final training pass...")
model.fit(train_ds, validation_data=val_ds, epochs=7)

# Save as the new standard format
model.save('valorant_final_brain.keras')
print("\nDONE! Your high-quality model is saved as 'valorant_final_brain.keras'")