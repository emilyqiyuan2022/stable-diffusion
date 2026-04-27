import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os

# 1. Load base model
model_id = "runwayml/stable-diffusion-v1-5"
pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to("cuda")

# 2. Configure LoRA for UNet
unet = pipe.unet
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    lora_dropout=0.1,
)
unet = get_peft_model(unet, lora_config)
unet.print_trainable_parameters()

# 3. Prepare dataset
class StyleDataset(Dataset):
    def __init__(self, img_dir, tokenizer, size=512):
        self.img_dir = img_dir
        self.images = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))]
        self.transform = transforms.Compose([
            transforms.Resize(size),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.img_dir, self.images[idx])).convert("RGB")
        img = self.transform(img)
        text = "a photo in my unique style"
        tokens = self.tokenizer(text, return_tensors="pt", padding="max_length", max_length=77, truncation=True)
        return {"pixel_values": img, "input_ids": tokens.input_ids.squeeze()}

dataset = StyleDataset("./my_style/", pipe.tokenizer)
dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

# 4. Freeze VAE and text encoder
pipe.vae.requires_grad_(False)
pipe.text_encoder.requires_grad_(False)

# 5. Training loop with VAE encoding
optimizer = torch.optim.AdamW(unet.parameters(), lr=1e-4)
unet.train()

for epoch in range(5):
    for batch in dataloader:
        # Move pixel values to GPU
        pixel_values = batch["pixel_values"].to("cuda", dtype=torch.float16)
        input_ids = batch["input_ids"].to("cuda")

        # Encode images into latent space (FIX: convert 3-channel RGB to 4-channel latent)
        with torch.no_grad():
            latents = pipe.vae.encode(pixel_values).latent_dist.sample()
            latents = latents * pipe.vae.config.scaling_factor

        # Sample noise and timesteps
        noise = torch.randn_like(latents)
        timesteps = torch.randint(0, pipe.scheduler.config.num_train_timesteps, (latents.shape[0],)).long().to("cuda")

        # Add noise to latents
        noisy_latents = pipe.scheduler.add_noise(latents, noise, timesteps)

        # Get text embeddings
        encoder_hidden_states = pipe.text_encoder(input_ids)[0]

        # Predict noise
        noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

        # Compute loss
        loss = torch.nn.functional.mse_loss(noise_pred, noise)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    print(f"Epoch {epoch} loss: {loss.item()}")

# 6. Inference
pipe.unet = unet
prompt = "a photo in my unique style, high quality"
with torch.no_grad():
    image = pipe(prompt, num_inference_steps=25).images[0]
image.save("my_style_output.png")
print("Done! Check my_style_output.png in the Files sidebar.")