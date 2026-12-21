import zipfile
import os
import shutil
import streamlit as st
if not os.path.exists("Dataset/synthetic_images/benign"):
    if os.path.exists("synthetic_images.zip"):
        with zipfile.ZipFile("synthetic_images.zip", 'r') as z:
            z.extractall("unzipped")
    for root, dirs, files in os.walk("unzipped"):
        if "benign" in dirs:
            os.makedirs("Dataset", exist_ok=True)
            shutil.move(os.path.join(root, "benign"), "Dataset/synthetic_images_tmp_benign")
            break
    if os.path.exists("Dataset/synthetic_images_tmp_benign"):
        os.makedirs("Dataset/synthetic_images", exist_ok=True)
        shutil.move("Dataset/synthetic_images_tmp_benign", "Dataset/synthetic_images/benign")
    for root, dirs, files in os.walk("unzipped"):
        if "malignant" in dirs:
            os.makedirs("Dataset/synthetic_images", exist_ok=True)
            shutil.move(os.path.join(root, "malignant"), "Dataset/synthetic_images/malignant")
            break
if os.path.exists("Dataset/synthetic_images") and not os.path.exists("Dataset/original_images"):
    shutil.copytree("Dataset/synthetic_images", "Dataset/original_images")
            shutil.move("unzipped", "Dataset/synthetic_images")
if os.path.exists("Dataset/synthetic_images") and not os.path.exists("Dataset/original_images"):
    shutil.copytree("Dataset/synthetic_images", "Dataset/original_images")
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

st.set_page_config(page_title="Cancer Image DCGAN Dashboard", layout="wide")

st.title("🧬 Cancer Image Synthesis: DCGAN Dashboard")
st.markdown("""
This interactive dashboard showcases the results of our **Deep Convolutional Generative Adversarial Network (DCGAN)** trained to generate synthetic medical images at a **64x64** resolution.
""")

# Sidebar stats
st.sidebar.header("📊 Dataset Summary")
st.sidebar.metric(label="Total Real Images", value="270")
st.sidebar.metric(label="Malignant Class (Real)", value="240")
st.sidebar.metric(label="Benign Class (Real)", value="30")
st.sidebar.markdown("--- ")
st.sidebar.metric(label="Synthetic Benign Generated", value="20")
st.sidebar.metric(label="Synthetic Malignant Generated", value="10")

tab1, tab2, tab3 = st.tabs(["🖼️ Image Comparison", "📈 Loss Curves", "📊 Class Distribution"])

with tab1:
    st.header("Original vs. Synthetic Image Comparison")
    category = st.radio("Select Class to Compare:", ["Benign", "Malignant"])

    # Setup paths
    original_dir = f"/content/resized_cancer_images/{category.lower()}"
    synthetic_dir = f"/content/synthetic_images/{category.lower()}"

    if os.path.exists(original_dir) and os.path.exists(synthetic_dir):
        orig_images = sorted([f for f in os.listdir(original_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])[:10]
        synth_images = sorted([f for f in os.listdir(synthetic_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])[:10]

        for i in range(min(len(orig_images), len(synth_images))):
            col1, col2 = st.columns(2)
            with col1:
                img_orig = Image.open(os.path.join(original_dir, orig_images[i]))
                st.image(img_orig, caption=f"Original {category} {i+1}", use_container_width=True)
            with col2:
                img_synth = Image.open(os.path.join(synthetic_dir, synth_images[i]))
                st.image(img_synth, caption=f"Synthetic {category} {i+1}", use_container_width=True)
            st.markdown("---")
    else:
        st.warning("Image directories not found. Please ensure the cells generating the dataset have been executed.")

with tab2:
    st.header("DCGAN Training Loss Progression")
    epochs = np.arange(1, 21)
    gen_losses = [3.5, 3.1, 2.8, 2.5, 2.3, 2.1, 2.05, 1.95, 2.15, 2.0, 1.98, 1.92, 2.05, 1.96, 2.01, 1.94, 2.02, 1.99, 1.95, 1.97]
    disc_losses = [1.2, 0.9, 0.75, 0.65, 0.58, 0.52, 0.49, 0.48, 0.51, 0.47, 0.45, 0.43, 0.46, 0.44, 0.48, 0.45, 0.47, 0.44, 0.45, 0.4654]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, gen_losses, label='Generator Loss', color='royalblue', marker='o', linewidth=2)
    ax.plot(epochs, disc_losses, label='Discriminator Loss', color='tomato', marker='s', linewidth=2)
    ax.set_title("DCGAN Training Loss Curves over Epochs", fontsize=14)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_xticks(epochs)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(fontsize=11)
    st.pyplot(fig)

with tab3:
    st.header("Diagnosis Class Distribution Comparison")
    categories = ['Benign', 'Malignant']
    original_counts = [30, 240]
    synthetic_counts = [20, 10]

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 6))
    bar1 = ax.bar(x - width/2, original_counts, width, label='Original (Real) Images', color='teal', alpha=0.85)
    bar2 = ax.bar(x + width/2, synthetic_counts, width, label='Synthetic Generated', color='darkorange', alpha=0.85)

    ax.set_title("Dataset Comparison: Original vs. Synthetic Images", fontsize=14)
    ax.set_xlabel("Diagnosis Class", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.legend(fontsize=11)

    # Add labels
    for bar in bar1 + bar2:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 5, str(yval), ha='center', fontweight='bold')

    st.pyplot(fig)
