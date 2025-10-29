import streamlit as st
from PIL import Image
import torch
from transformers import AutoModelForImageClassification, AutoFeatureExtractor
import openai

# Initialize OpenAI
openai.api_key = "YOUR_API_KEY"

st.set_page_config(page_title="GreenVision 🌱", page_icon="🌿")
st.title("🌱 GreenVision: AI for a Cleaner Planet")
st.write("Upload an image and let AI detect pollution or greenery.")

uploaded_file = st.file_uploader("📸 Upload a photo...", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    st.write("🔍 Analyzing the image...")

    extractor = AutoFeatureExtractor.from_pretrained("microsoft/resnet-50")
    model = AutoModelForImageClassification.from_pretrained("microsoft/resnet-50")

    inputs = extractor(images=image, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits

    predicted_class_idx = logits.argmax(-1).item()
    labels = model.config.id2label
    prediction = labels[predicted_class_idx]

    st.success(f"✅ Detected Scene: **{prediction}**")

    # AI Eco Tip (text generation)
    prompt = f"The image shows {prediction}. Give 3 short eco-friendly tips related to it."
    response = openai.Completion.create(
        engine="gpt-3.5-turbo-instruct",
        prompt=prompt,
        temperature=0.7,
        max_tokens=100
    )
    tips = response.choices[0].text.strip()

    st.markdown("### 🌿 Eco Tips:")
    st.write(tips)
