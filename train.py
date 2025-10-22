import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
import requests
import gzip
import pickle
from model import build_cnn, train_model
from preprocessing import _preprocess_image
import cv2
from typing import List, Tuple


def download_quickdraw_data(categories: List[str], data_dir: str = "quickdraw_data") -> None:
    """
    Download QuickDraw dataset for specified categories.
    """
    base_url = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"
    
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    
    for category in categories:
        filename = f"{category.replace(' ', '%20')}.npy"
        filepath = os.path.join(data_dir, f"{category}.npy")
        
        if os.path.exists(filepath):
            print(f"Already downloaded: {category}")
            continue
            
        url = base_url + filename
        try:
            print(f"Downloading {category}...")
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"Downloaded: {category}")
            
        except Exception as e:
            print(f"Failed to download {category}: {e}")


def load_and_preprocess_data(categories: List[str], samples_per_class: int = 300, 
                           data_dir: str = "quickdraw_data") -> Tuple[np.ndarray, np.ndarray]:
    """
    Load and preprocess QuickDraw data to match app preprocessing.
    """
    X = []
    y = []
    
    for label_idx, category in enumerate(categories):
        filepath = os.path.join(data_dir, f"{category}.npy")
        
        if not os.path.exists(filepath):
            print(f"File not found: {filepath}")
            continue
            
        try:
            # Load the data
            data = np.load(filepath)
            
            # Take specified number of samples
            n_samples = min(samples_per_class, len(data))
            data = data[:n_samples]
            
            print(f"Processing {category}: {n_samples} samples")
            
            for sketch_array in data:
                # Reshape from 784 to 28x28 (QuickDraw native format)
                sketch_28x28 = sketch_array.reshape(28, 28)
                
                # Convert to 0-255 uint8 and invert (QuickDraw has white background, black strokes)
                sketch_28x28 = sketch_array.reshape(28, 28).astype(np.uint8)
                
                # Resize to match our app input size (64x64)
                sketch_64x64 = cv2.resize(sketch_28x28, (64, 64), interpolation=cv2.INTER_AREA)
                
                # Normalize to [0, 1] and ensure black strokes on white background
                sketch_normalized = sketch_64x64.astype(np.float32) / 255.0
                
                # Add channel dimension [H, W, 1]
                sketch_normalized = np.expand_dims(sketch_normalized, axis=-1)
                
                X.append(sketch_normalized)
                y.append(label_idx)
                
        except Exception as e:
            print(f"Error processing {category}: {e}")
            continue
    
    X = np.array(X)
    y = np.array(y)
    
    return X, y


def create_dataset(categories: List[str], samples_per_class: int = 1000, 
                  validation_split: float = 0.2) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """
    Create TensorFlow datasets for training and validation.
    """
    print("Loading and preprocessing data...")
    X, y = load_and_preprocess_data(categories, samples_per_class)
    
    if len(X) == 0:
        raise ValueError("No data loaded! Check if QuickDraw files exist.")
    
    # Shuffle before splitting
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    X = X[indices]
    y = y[indices]



    # Convert labels to categorical
    y_categorical = keras.utils.to_categorical(y, num_classes=len(categories))
    
    # Split data
    split_idx = int(len(X) * (1 - validation_split))
    
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y_categorical[:split_idx], y_categorical[split_idx:]
    
    # Create TensorFlow datasets
    train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    train_dataset = (
        train_dataset
        .shuffle(10000)
        .map(lambda x, y: (tf.image.random_flip_left_right(x), y))
        .batch(32)
        .prefetch(tf.data.AUTOTUNE)
    )

    
    val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
    val_dataset = val_dataset.batch(32).prefetch(tf.data.AUTOTUNE)
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    
    return train_dataset, val_dataset


def main():
    # Load categories from labels.txt
    with open("labels.txt", "r") as f:
        categories = [line.strip() for line in f if line.strip()]
    
    print(f"Training on {len(categories)} categories: {categories}")
    
    # Download data (this will take time)
    print("Downloading QuickDraw data...")
    download_quickdraw_data(categories)
    
    # Create datasets
    train_dataset, val_dataset = create_dataset(
        categories, 
        samples_per_class=100,  # Reduce if you have memory issues
        validation_split=0.2
    )
    
    # Build and train model
    # Build and train model
    model = build_cnn(input_shape=(64, 64, 1), num_classes=len(categories))

    # COMPILE THE MODEL BEFORE TRAINING
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    print("Starting training...")
    history = train_model(
        model=model,
        train_data=train_dataset,
        val_data=val_dataset,
        epochs=50,
        model_path="models/sketch_cnn.h5"
    )
    
    print("Training completed!")
    print(f"Model saved to: models/sketch_cnn.h5")
    
    # Print final accuracy
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    print(f"Final training accuracy: {final_train_acc:.4f}")
    print(f"Final validation accuracy: {final_val_acc:.4f}")


if __name__ == "__main__":
    main()
