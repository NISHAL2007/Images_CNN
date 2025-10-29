from tensorflow.keras.models import load_model
import gradio as gr
import numpy as np
from tensorflow.keras.preprocessing import image

# Load your trained model (ensure this file matches your last training)
model = load_model("my_cnn_model.h5")

# Hardcoded class names -- ORDER MUST MATCH TRAINING!
class_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

def predict(img):
    # Preprocess the input image
    img = img.resize((64, 64))  # must match training
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # must match training

    # Predict and debug outputs
    preds = model.predict(img_array)
    print("Prediction vector:", preds)              # Shows model output
    print("Class names:", class_names)
    idx = np.argmax(preds)
    print("Chosen index:", idx, "Chosen class:", class_names[idx])

    if idx >= len(class_names):
        return {"Error": "Class index out of range. Check class_names list and model output."}
    confidence = float(np.max(preds))
    return {class_names[idx]: confidence}

iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=3),
    title="Emotion Recognition UI"
)
iface.launch()
