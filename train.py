import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os


# Define paths
data_dir = './data'
train_dir = os.path.join(data_dir, 'train')
test_dir = os.path.join(data_dir, 'test')
val_dir = os.path.join(data_dir, 'val')

# Image parameters
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32  # Reduced for better learning
NUM_CLASSES = 5

print("="*60)
print("FIXED TRAINING SCRIPT - MobileNetV2")
print("="*60)
print("\nLoading datasets...")

# CRITICAL FIX: Use MobileNetV2 preprocessing (not just /255)
def preprocess_images(image, label):
    image = tf.cast(image, tf.float32)
    # This is the key fix - proper MobileNetV2 preprocessing
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    return image, label

# Create datasets
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    train_dir,
    labels='inferred',
    label_mode='int',
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=42
)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    test_dir,
    labels='inferred',
    label_mode='int',
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    shuffle=False,
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    val_dir,
    labels='inferred',
    label_mode='int',
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    shuffle=False,
)

# Apply preprocessing
print("Applying MobileNetV2 preprocessing...")
train_ds = train_ds.map(preprocess_images, num_parallel_calls=tf.data.AUTOTUNE)
val_ds = val_ds.map(preprocess_images, num_parallel_calls=tf.data.AUTOTUNE)
test_ds = test_ds.map(preprocess_images, num_parallel_calls=tf.data.AUTOTUNE)

# Performance optimization
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

print("Building model with data augmentation...")

# Data augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
])

# Build the model
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    include_top=False,
    weights='imagenet'
)

base_model.trainable = False  # Freeze for faster training

model = tf.keras.Sequential([
    data_augmentation,
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')
])

# Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

model.summary()

# Better callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        verbose=1
    )
]

print("\n" + "="*60)
print("Training (you should see >60% accuracy by epoch 5)...")
print("="*60 + "\n")

# Train with fewer epochs
epochs = 20  # Much less than 100!

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs,
    callbacks=callbacks,
    verbose=1
)

# Evaluate
print("\n" + "="*60)
print("Evaluating model on test set...")
print("="*60)
test_loss, test_accuracy = model.evaluate(test_ds)
print(f"\n✅ Test Loss: {test_loss:.4f}")
print(f"✅ Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# CRITICAL FIX: Save with .keras extension
print("\nSaving model...")
model_save_path = './trained_model.keras'
model.save(model_save_path)
print(f"✅ Model saved to: {model_save_path}")

# Also export as SavedModel for compatibility
savedmodel_path = './trained_model'
model.export(savedmodel_path)
print(f"✅ SavedModel exported to: {savedmodel_path}/")

# Summary
print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
print(f"Epochs trained: {len(history.history['loss'])}")
print(f"Best val accuracy: {max(history.history['val_accuracy']):.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")
print("\nCompare to your old results:")
print(f"  Old: 43% accuracy after 47 epochs")
print(f"  New: {test_accuracy*100:.1f}% accuracy after {len(history.history['loss'])} epochs")
print("="*60)