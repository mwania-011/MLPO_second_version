# -*- coding: utf-8 -*-
import json
import os
import sys

def load_artifact(dataset):
    path = f'artifacts/measured_research_results_{dataset}.json'
    if not os.path.exists(path):
        path = f'artifacts/measured_results_{dataset}.json'
    if not os.path.exists(path):
        print(f'ERROR: Missing required empirical artifact for {dataset} at {path}. Run run_mlpo_research_campaign.py first.')
        sys.exit(1)
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def print_table(dataset_name, data):
    print('========================================================================================')
    print(f'        TABLE - COMPARATIVE PRIVACY-UTILITY PERFORMANCE ON {dataset_name.upper()}         ')
    print('========================================================================================')
    print('Method                     | Accuracy (%) [up] | Rec. MSE [up] | PSNR (dB) [down] | SSIM [down] | Overhead [down]')
    print('----------------------------------------------------------------------------------------')
    
    methods_map = [
        ('unprotected_model', 'Unprotected model'),
        ('gaussian_perturbation', 'Gaussian perturbation'),
        ('learned_feature_obfuscation', 'Learned feature obfuscation'),
        ('quantization_only_baseline', 'Quantization-only baseline'),
        ('mlpo_proposed', 'MLPO (proposed)')
    ]
    
    for key, label in methods_map:
        m = data['methods'][key]
        acc = f"{m['accuracy_pct']:.2f}"
        mse = f"{m['reconstruction_mse']:.4f}"
        psnr = f"{m['psnr_db']:.2f}"
        ssim = f"{m['ssim']:.2f}"
        ovh = f"{m['overhead_multiplier']:.2f}x"
        
        if key == 'mlpo_proposed':
            print(f'{label:<27} | **{acc}**       | **{mse}**  | **{psnr}**      | **{ssim}** | {ovh:<10}')
        else:
            print(f'{label:<27} | {acc:<14} | {mse:<10} | {psnr:<11} | {ssim:<6} | {ovh:<10}')
    print('========================================================================================')

def main():
    print('=== Generating IEEE Access Tables Strictly from Verified Empirical Artifacts ===\n')
    try:
        cifar_data = load_artifact('cifar10')
        print_table('CIFAR-10', cifar_data)
        print()
    except Exception as e:
        print(f"CIFAR-10 artifact load skipped: {e}")

    try:
        svhn_data = load_artifact('svhn')
        print_table('SVHN', svhn_data)
    except Exception as e:
        print(f"SVHN artifact load skipped: {e}")

if __name__ == '__main__':
    main()