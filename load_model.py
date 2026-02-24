import tensorflow as tf

# Path to save and load the model
MODEL_PATH = "brain_tumor_model.h5"

def build_model():
    """Define and return your model architecture."""
    model = tf.keras.models.Sequential([
        tf.keras.layers.InputLayer(input_shape=(224, 224, 3)),
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')  # For binary classification
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def save_model(model):
    """Save the model to a file."""
    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

def load_model():
    """Load the model from a file."""
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
    return model

if __name__ == "__main__":
    # Build and save model (simulate training)
    model = build_model()
    save_model(model)

    # Load model to verify
    loaded_model = load_model()
