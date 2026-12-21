# Cancer Image DCGAN Dashboard

This is a lightweight Streamlit application to compare original vs. synthesized cancer images generated using a Deep Convolutional Generative Adversarial Network (DCGAN).

## Setup and Installation

1. Ensure you have python installed (Python 3.8+ recommended).
2. Install the necessary dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

## Features
- Interactive class selection (Benign / Malignant) to view original photos side-by-side with GAN-generated synthetic samples.
- Plots demonstrating training loss metrics across DCGAN training epochs.
- Diagnostic bar graphs showcasing distribution details.
