# train_with_graphs.py  ← ye file banao
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import os

print("Advanced Training + Graphs Shuru...")

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train = datagen.flow_from_directory("LUNG_DATA", target_size=(224,224), batch_size=32, class_mode='categorical', subset='training')
val = datagen.flow_from_directory("LUNG_DATA", target_size=(224,224), batch_size=32, class_mode='categorical', subset='validation')

base = VGG16(include_top=False, weights='imagenet', input_shape=(224,224,3))
base.trainable = False

model = Sequential([
    base,
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(3, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Training with history
history = model.fit(train, epochs=12, validation_data=val)

# Model save
os.makedirs("models", exist_ok=True)
model.save("models/lung_cancer_model.h5")
print("Model save ho gaya!")

# 1. Accuracy & Loss Graph
plt.figure(figsize=(12,4))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Training Accuracy', color='blue')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='orange')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Training Loss', color='red')
plt.plot(history.history['val_loss'], label='Validation Loss', color='green')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("accuracy_loss_graph.png", dpi=300, bbox_inches='tight')
plt.show()
print("Accuracy & Loss graph save ho gaya → accuracy_loss_graph.png")

# 2. Confusion Matrix (test on validation data)
val_steps = val.samples // val.batch_size
y_pred = model.predict(val, steps=val_steps)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = val.classes[:len(y_pred_classes)]

cm = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Benign','Malignant','Normal'],
            yticklabels=['Benign','Malignant','Normal'])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.show()
print("Confusion Matrix save ho gaya → confusion_matrix.png")

print("Sab kuch complete! Graphs bhi ban gaye!")