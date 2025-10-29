from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import gradio as gr
import numpy as np

# 1. Load your trained model (you must have saved it as "my_cnn_model.h5" after training)
model = load_model("my_cnn_model.h5")  # <-- Ensure this file exists in your working directory!

# 2. Setup train_generator ONLY to get class names (no need to load all data, just class_indices)
train_datagen = ImageDataGenerator(rescale=1./255)
train_generator = train_datagen.flow_from_directory(
    "DATASET/train",         # <-- Replace with your actual path as needed
    target_size=(64, 64),
    batch_size=1,            # Small, just to extract labels
    class_mode="categorical"
)
class_names = list(train_generator.class_indices.keys())

# 3. Define prediction function for Gradio
def predict(img):
    img = img.resize((64, 64))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    preds = model.predict(img_array)
    pred_class = class_names[np.argmax(preds)]
    confidence = float(np.max(preds))
    return {pred_class: confidence}

# 4. Setup Gradio UI
iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=3),
    title="Emotion Recognition UI"
)
iface.launch()
