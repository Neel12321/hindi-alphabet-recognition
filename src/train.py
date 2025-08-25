import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
import datetime
import json

# Import local modules
from data_loader import DataLoader
from model import get_model

# Set random seed for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

# Define paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
TRAIN_DIR = os.path.join(BASE_DIR, 'datasets', 'train')
VAL_DIR = None  # Set to None to use train-val split
MODEL_DIR = os.path.join(BASE_DIR, 'saved_models')
LOG_DIR = os.path.join(BASE_DIR, 'logs')

# Create directories if they don't exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# Training parameters
BATCH_SIZE = 32
IMG_SIZE = (128, 128)
EPOCHS = 50
MODEL_TYPE = 'mobilenet'  # Options: 'mobilenet', 'efficientnet', 'custom_cnn'
LEARNING_RATE = 0.001
DROPOUT_RATE = 0.5
FINE_TUNE_LAYERS = 23  # Number of layers to fine-tune in transfer learning models

# Initialize data loader
print("Initializing data loader...")
data_loader = DataLoader(
    TRAIN_DIR, 
    VAL_DIR, 
    img_size=IMG_SIZE, 
    batch_size=BATCH_SIZE,
    validation_split=0.2  # Use 20% of training data for validation
)
num_classes = data_loader.num_classes
print(f"Found {num_classes} classes")

# Get training and validation data
train_data = data_loader.get_train_data(augmentation=True)
val_data = data_loader.get_val_data()

# Calculate class weights to handle imbalanced datasets
class_weights = data_loader.get_class_weights()
print("Class weights:", class_weights)

# Create the model
print(f"Creating {MODEL_TYPE} model...")
model = get_model(
    model_type=MODEL_TYPE,
    num_classes=num_classes,
    input_shape=IMG_SIZE + (3,),  # Add channel dimension
    learning_rate=LEARNING_RATE,
    dropout_rate=DROPOUT_RATE,
    fine_tune_layers=FINE_TUNE_LAYERS
)

# Display model summary
model.summary()

# Define callbacks
timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
model_path = os.path.join(MODEL_DIR, f"hindi_character_model_{timestamp}.h5")
log_dir = os.path.join(LOG_DIR, timestamp)

callbacks = [
    # Save the best model based on validation accuracy
    ModelCheckpoint(
        filepath=model_path,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    # Stop training when validation loss stops improving
    EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    # Reduce learning rate when validation loss plateaus
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1
    ),
    # TensorBoard logging
    TensorBoard(log_dir=log_dir)
]

# Train the model
print("Starting training...")
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# Save the final model
final_model_path = os.path.join(MODEL_DIR, f"hindi_character_model_final_{timestamp}.h5")
model.save(final_model_path)
print(f"Model saved to {final_model_path}")

# Save training history
history_path = os.path.join(LOG_DIR, f"history_{timestamp}.json")
with open(history_path, 'w') as f:
    # Convert numpy values to Python native types for JSON serialization
    history_dict = {}
    for key, value in history.history.items():
        history_dict[key] = [float(v) for v in value]
    json.dump(history_dict, f)
print(f"Training history saved to {history_path}")

# Plot training history
plt.figure(figsize=(12, 5))

# Plot training & validation accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train')
if 'val_accuracy' in history.history:
    plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('Model accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(loc='upper left')

# Plot training & validation loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train')
if 'val_loss' in history.history:
    plt.plot(history.history['val_loss'], label='Validation')
plt.title('Model loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(loc='upper left')

plt.tight_layout()
plt.savefig(os.path.join(LOG_DIR, f"training_plot_{timestamp}.png"))
plt.show()

print("Training completed!")