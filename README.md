Character-Level GPT (PyTorch)

A minimal, fully functional implementation of a decoder-only Transformer (GPT) model, trained at the character level on classic text data (e.g., Shakespeare). This project demonstrates the core architecture necessary for modern large language models, including multi-head self-attention, pre-normalization, and efficient GPU usage.

🚀 Setup and Run

Prerequisites

Python: Python 3.8+

Conda Environment: (Recommended, as you are already using it)

1. Create and Activate Conda Environment

Open your terminal or Anaconda Prompt and run:

conda create -n gpt_char_env python=3.10
conda activate gpt_char_env


2. Install Dependencies

Install PyTorch and other required libraries, ensuring you install the CUDA-enabled version for GPU usage.

If you have a modern NVIDIA GPU and CUDA installed globally (as you do):

# Install dependencies from requirements.txt
pip install -r requirements.txt
# OR, install PyTorch with CUDA manually (e.g., for CUDA 11.8)
# pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)


3. Prepare Data

The model expects the training text in a file named input.txt.

Option A (Recommended): Download the full Tiny Shakespeare text and save it as input.txt in the root directory.

Option B: Use the placeholder input.txt provided in this repository, but note the model performance will be poor.

4. Run Training

Execute the main Python script:

python train.py


The script will:

Initialize the model on the GPU (device=cuda) if available.

Train for 5,000 iterations, printing loss every 500 steps.

After training, generate 10,000 tokens of new text.

Save the generated text to generated_output.txt.

🧠 Model Architecture Highlights

This model is configured as a small GPT-2 style network:

Hyperparameter

Value

Description

n_embd

384

Embedding dimension (size of K, Q, V vectors per block).

n_head

6

Number of parallel attention heads.

n_layer

6

Number of stacked Transformer decoder blocks.

block_size

256

Maximum context length (how many previous characters the model can "see").

learning_rate

3e-4

Small, stable learning rate suitable for Transformers.

LayerNorm

Pre-Normalization

Layer normalization is applied before the Multi-Head Attention and Feed-Forward layers, which is crucial for stable training.

Initialization

Custom _init_weights

Weights are initialized with a small Gaussian distribution (std=0.02) to ensure stable initial gradients and faster convergence.
