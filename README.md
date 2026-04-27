# Stable Diffusion LoRA Fine-Tuning for Style Adaptation

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/🤗%20Diffusers-0.25+-ff9d00.svg)](https://huggingface.co/docs/diffusers/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A hands-on exploration of diffusion models and parameter-efficient fine-tuning, developed as preparation for research in generative vision and world models.

<p align="center">
  <img src="my_style_output.png" alt="Generated Style Sample" width="400"/>
</p>

## 🎯 Project Overview

This project fine-tunes **Stable Diffusion v1.5** on a small custom style dataset using **LoRA (Low-Rank Adaptation)** . The goal is to gain practical, end-to-end experience with:

- **Latent Diffusion Models**: Understanding how images are encoded into latent space, perturbed with noise, and progressively denoised.
- **DDIM Sampling**: Using `DPMSolverMultistepScheduler` for efficient reverse diffusion.
- **Parameter-Efficient Fine-Tuning**: Training only **0.18%** of the UNet's parameters via LoRA adapters attached to attention layers.
- **Hugging Face Ecosystem**: Leveraging `diffusers`, `peft`, and `transformers` libraries.

The entire pipeline is implemented in **PyTorch** and runs on a single T4 GPU (Google Colab).

## 🔬 Technical Implementation

### Model Architecture

| Component | Role |
| :--- | :--- |
| **VAE Encoder** | Compresses 512×512 RGB images → 64×64×4 latent representations |
| **CLIP Text Encoder** | Embeds text prompts into conditioning vectors |
| **UNet (with LoRA)** | Predicts noise residuals at each diffusion timestep; **only attention layers are fine-tuned** |
| **VAE Decoder** | Reconstructs denoised latents back to pixel space |
| **DDIM Scheduler** | Orchestrates the iterative denoising process (25 steps) |

### Training Loop Essentials

```python
# 1. Encode images to latent space (fixes 3-channel → 4-channel mismatch)
latents = pipe.vae.encode(pixel_values).latent_dist.sample()
latents = latents * pipe.vae.config.scaling_factor

# 2. Forward diffusion: add noise to latents
noise = torch.randn_like(latents)
noisy_latents = pipe.scheduler.add_noise(latents, noise, timesteps)

# 3. Predict noise with fine-tuned UNet
noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

# 4. MSE loss between predicted and true noise
loss = F.mse_loss(noise_pred, noise)

```

##  📁 Repository Structure

.
├── stable_diffusion.py                # Complete Colab notebook with annotations
├── my_style_output.png                # Final generated style sample
├── README.md                          # This file
└── LICENSE                            # MIT License

## 🚀 Quick Start

1. Click File → Open notebook → GitHub and paste this repository URL.
2. Go to Runtime → Change runtime type → Select T4 GPU.
3. !pip install -q diffusers accelerate peft transformers torchvision
4. Run the .py file.

