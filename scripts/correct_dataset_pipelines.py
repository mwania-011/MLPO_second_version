# scripts/correct_dataset_pipelines.py
import os
import torch
import torchvision
import torchvision.transforms as transforms
import hashlib

def get_dataloaders(dataset_name, data_dir=r"C:\Users\chosun\Desktop\MLPO\MLPO-v4-GitHub\data", batch_size=128):
    dataset_name_clean = dataset_name.lower().strip()
    
    if dataset_name_clean == 'cifar10':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        
        trainset = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform_train)
        testset = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform_test)
        
        # Verify sizes
        assert len(trainset) == 50000, f"Expected 50000 CIFAR-10 train samples, got {len(trainset)}"
        assert len(testset) == 10000, f"Expected 10000 CIFAR-10 test samples, got {len(testset)}"
        
    elif dataset_name_clean == 'svhn':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
        ])
        
        trainset = torchvision.datasets.SVHN(root=data_dir, split='train', download=True, transform=transform_train)
        testset = torchvision.datasets.SVHN(root=data_dir, split='test', download=True, transform=transform_test)
        
        # Verify sizes
        assert len(trainset) == 73257, f"Expected 73257 SVHN train samples, got {len(trainset)}"
        assert len(testset) == 26032, f"Expected 26032 SVHN test samples, got {len(testset)}"
    else:
        raise ValueError(f"CRITICAL DISCREPANCY: Dataset '{dataset_name}' is invalid or unsupported.")

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
    manifest = {
        "dataset_name": dataset_name_clean,
        "train_samples": len(trainset),
        "test_samples": len(testset),
        "data_dir": data_dir
    }
    
    return trainloader, testloader, manifest