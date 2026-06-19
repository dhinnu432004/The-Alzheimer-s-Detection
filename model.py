import os        
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 1. SET CONSTANTS & DIRECTORIES
# Replace 'dataset_path' with your local folder path containing the brain MRI images
DATASET_DIR = "C:\Users\Dinesh\Downloads\alzheimers_disease_data.csv" 
IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 32
EPOCHS = 10

# 2. DATA PREPROCESSING & AUGMENTATION
print("Loading and preprocessing data...")
datagen = ImageDataGenerator(
    rescale=1./255,          # Normalize pixel values between 0 and 1
    validation_split=0.2     # Split 20% of data for testing/validation
)

train_generator = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_generator = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# Get the absolute number of diagnostic classes (typically 4 for Alzheimer's datasets)
num_classes = train_generator.num_classes

# 3. ARCHITECTING THE CNN MODEL
print("Building the CNN architecture...")
model = Sequential([
    # First Convolutional Block
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),
    
    # Second Convolutional Block
    Conv2D(64, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),
    
    # Third Convolutional Block
    Conv2D(128, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),
    
    # Flattening and Dense Layers
    Flatten(),
    Dense(512, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(num_classes, activation='softmax') # Softmax output for multi-class classification
])

# 4. COMPILE THE MODEL
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# 5. TRAIN THE MODEL
print("Starting training loop...")
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator
)

# 6. SAVE THE TRAINED MODEL
model.save("alzheimers_cnn_model.h5")
print("Model saved successfully as 'alzheimers_cnn_model.h5'!")
