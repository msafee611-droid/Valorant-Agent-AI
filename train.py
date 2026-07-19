import tensorflow as tf


DATA_PATH = r"NULL" #ADD DATASET HERE
MODEL_PATH = "valorant_final_brain.keras"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32



model = tf.keras.models.load_model(MODEL_PATH)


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



base_model = model.layers[1]

base_model.trainable = True



for layer in base_model.layers[:-20]:
    layer.trainable = False



model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


print("Improving existing AI...")

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5
)



model.save("valorant_final_brain.keras")

print("DONE! AI updated.")