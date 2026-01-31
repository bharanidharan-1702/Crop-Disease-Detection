import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# -----------------------------
# Load trained model
# -----------------------------
model = tf.keras.models.load_model("crop_disease_model.h5")
print("✅ Model loaded successfully")

# -----------------------------
# Class names (MUST match training order)
# -----------------------------
class_names = [
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Healthy"
]

# -----------------------------
# Load and preprocess image
# -----------------------------
img_path = "test_image.jpg"   # change name if needed

img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# -----------------------------
# Predict
# -----------------------------
prediction = model.predict(img_array)
predicted_index = np.argmax(prediction)
predicted_class = class_names[predicted_index]
confidence = np.max(prediction) * 100

# -----------------------------
# Output
# -----------------------------
print("🌱 Predicted Disease :", predicted_class)
print("📊 Confidence        : {:.2f}%".format(confidence))

