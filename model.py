import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Tuple, List
import numpy as np


def build_cnn(input_shape: Tuple[int, int, int], num_classes: int) -> keras.Model:
    """Build a minimal but effective CNN for sketch recognition."""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        
        # First block
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second block  
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Third block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Classifier
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model


def load_or_build_model(
    model_path: str, 
    input_shape: Tuple[int, int, int], 
    num_classes: int
) -> keras.Model:
    """Load existing model or build a new one if it doesn't exist."""
    # Create models directory if it doesn't exist
    model_dir = os.path.dirname(model_path)
    if model_dir and not os.path.exists(model_dir):
        os.makedirs(model_dir)
    
    model = build_cnn(input_shape, num_classes)
    
    # Try to load weights if they exist
    weights_path = model_path.replace('.h5', '.weights.h5')
    if os.path.exists(weights_path):
        try:
            model.load_weights(weights_path)
            print(f"Loaded pre-trained weights from {weights_path}")
        except Exception as e:
            print(f"Could not load weights: {e}")
            print("Using randomly initialized weights")
    else:
        print("No pre-trained weights found - using randomly initialized weights")
    
    # Compile the model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def predict_topk(
    model: keras.Model, 
    batch: tf.Tensor, 
    labels: List[str], 
    k: int = 3
) -> List[Tuple[str, float]]:
    """Get top-k predictions."""
    k = min(k, len(labels))
    
    predictions = model.predict(batch, verbose=0)
    top_indices = tf.math.top_k(predictions[0], k=k).indices.numpy()
    top_probs = tf.math.top_k(predictions[0], k=k).values.numpy()
    
    results = []
    for idx, prob in zip(top_indices, top_probs):
        if idx < len(labels):
            results.append((labels[idx], float(prob)))
    
    return results


def train_model(
    model: keras.Model,
    train_data: tf.data.Dataset,
    val_data: tf.data.Dataset,
    epochs: int = 30,  # Reduced epochs
    model_path: str = None
) -> keras.callbacks.History:
    """Train with strong regularization."""
    callbacks = [
        keras.callbacks.EarlyStopping(
            patience=5,  # Stop early if not improving
            restore_best_weights=True
        )
    ]
    
    if model_path:
        callbacks.append(
            keras.callbacks.ModelCheckpoint(
                model_path.replace('.h5', '.weights.h5'),  # CHANGED THIS LINE
                save_best_only=True,
                save_weights_only=True,
                monitor='val_accuracy'
            )
        )
    
    history = model.fit(
        train_data,
        epochs=epochs,
        validation_data=val_data,
        callbacks=callbacks,
        verbose=1
    )
    
    return history