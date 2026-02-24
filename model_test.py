import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score

# Load and prepare data
def load_data(no_tumor_path, tumor_path):
    x_data = []
    y_data = []

    for img_name in os.listdir(no_tumor_path):
        img_path = os.path.join(no_tumor_path, img_name)
        img = cv2.imread(img_path)
        img = cv2.resize(img, (224, 224))
        img = img / 255.0
        x_data.append(img)
        y_data.append(0)

    for img_name in os.listdir(tumor_path):
        img_path = os.path.join(tumor_path, img_name)
        img = cv2.imread(img_path)
        img = cv2.resize(img, (224, 224))
        img = img / 255.0
        x_data.append(img)
        y_data.append(1)

    return np.array(x_data), np.array(y_data)

# Improved CNN model
def build_improved_model():
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Train the model with early stopping
def train_model(x_train, y_train, x_val, y_val, epochs=50, batch_size=32):
    model = build_improved_model()
    early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    history = model.fit(x_train, y_train,
                        epochs=epochs,
                        batch_size=batch_size,
                        validation_data=(x_val, y_val),
                        shuffle=True,
                        callbacks=[early_stop])
    return model, history

# Load data
train_no_tumor = 'Brain_Tumor_Data/Training/no_tumor'
train_tumor = 'Brain_Tumor_Data/Training/pituitary_tumor'
test_no_tumor = 'Brain_Tumor_Data/Testing/no_tumor'
test_tumor = 'Brain_Tumor_Data/Testing/pituitary_tumor'

x_train, y_train = load_data(train_no_tumor, train_tumor)
x_test, y_test = load_data(test_no_tumor, test_tumor)

# Shuffle training data
shuffle_idx = np.random.permutation(len(x_train))
x_train, y_train = x_train[shuffle_idx], y_train[shuffle_idx]

# Train
model, history = train_model(x_train, y_train, x_test, y_test, epochs=10, batch_size=32)

# Save
model.save('brain_tumor_model_improved.h5')
print("Improved model saved.")

# Evaluate
predictions = model.predict(x_test)
predicted_labels = (predictions > 0.5).astype(int).reshape(-1)
acc = accuracy_score(y_test, predicted_labels)
print(f"Improved model accuracy on test set: {acc * 100:.2f}%")
