# scripts/measured_reconstruction_attack.py
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import math

class ResidualMLPDecoder(nn.Module):
    def __init__(self, input_dim=512, output_shape=(3, 32, 32)):
        super(ResidualMLPDecoder, self).__init__()
        self.output_shape = output_shape
        flat_dim = output_shape[0] * output_shape[1] * output_shape[2]
        
        self.fc1 = nn.Linear(input_dim, 1024)
        self.res_block = nn.Sequential(
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024)
        )
        self.fc_out = nn.Linear(1024, flat_dim)

    def forward(self, x):
        h = self.fc1(x)
        h = h + self.res_block(h)
        out = self.fc_out(h)
        return out.view(-1, *self.output_shape)

def calculate_psnr(mse_val):
    if mse_val <= 1e-10:
        return 100.0
    return 10.0 * math.log10(1.0 / mse_val)

def calculate_ssim_approx(img1, img2):
    # Structural Similarity index implementation across batch
    C1 = (0.01 * 1.0) ** 2
    C2 = (0.03 * 1.0) ** 2
    
    mu1 = img1.mean(dim=[2,3], keepdim=True)
    mu2 = img2.mean(dim=[2,3], keepdim=True)
    
    sigma1_sq = ((img1 - mu1) ** 2).mean(dim=[2,3], keepdim=True)
    sigma2_sq = ((img2 - mu2) ** 2).mean(dim=[2,3], keepdim=True)
    sigma12 = ((img1 - mu1) * (img2 - mu2)).mean(dim=[2,3], keepdim=True)
    
    ssim_map = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / ((mu1**2 + mu2**2 + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean().item()

def run_reconstruction_campaign(encoder_model, trainloader, testloader, device, attacker_epochs=20, lr=1e-3):
    encoder_model.eval()
    decoder = ResidualMLPDecoder().to(device)
    optimizer = optim.Adam(decoder.parameters(), lr=lr)
    criterion = nn.MSELoss()

    # Train Decoder
    for epoch in range(attacker_epochs):
        decoder.train()
        for imgs, _ in trainloader:
            imgs = imgs.to(device)
            with torch.no_grad():
                features = encoder_model.extract_features(imgs)
            recons = decoder(features)
            loss = criterion(recons, imgs)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Evaluate on held-out test set
    decoder.eval()
    total_mse = 0.0
    total_ssim = 0.0
    count = 0

    with torch.no_grad():
        for imgs, _ in testloader:
            imgs = imgs.to(device)
            features = encoder_model.extract_features(imgs)
            recons = decoder(features)
            
            mse = criterion(recons, imgs).item()
            ssim = calculate_ssim_approx(recons, imgs)
            
            total_mse += mse * imgs.size(0)
            total_ssim += ssim * imgs.size(0)
            count += imgs.size(0)

    final_mse = total_mse / count
    final_psnr = calculate_psnr(final_mse)
    final_ssim = total_ssim / count

    return {
        "reconstruction_mse": final_mse,
        "psnr_db": final_psnr,
        "ssim": final_ssim
    }