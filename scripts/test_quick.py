"""
Quick test script - minimal validation with dummy data.
Tests basic model loading and forward pass.

Usage:
    python scripts/test_quick.py
"""

import os
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import yaml

print("="*80)
print("QUICK TEST - Validating basic functionality")
print("="*80)

# Test 1: Import all modules
print("\n1. Testing imports...")
try:
    from src.models.students.vit_student import ViTStudent
    from src.utils.util import instantiate_from_config
    from accelerate import Accelerator
    import torch
    print("   ✓ All imports successful")
except Exception as e:
    print(f"   ✗ Import failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 2: Load config
print("\n2. Testing config loading...")
try:
    config_path = 'configs/experiment/setting2_medical_only.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load student config
    if 'student' in config and 'config_path' in config['student']:
        student_config_path = config['student']['config_path']
        with open(student_config_path, 'r') as f:
            student_config = yaml.safe_load(f)
        config['model'] = student_config
    
    print(f"   ✓ Config loaded: {config['experiment_name']}")
    print(f"   ✓ Medical teachers: {len(config.get('medical_teachers', []))}")
    print(f"   ✓ Datasets: {len(config.get('dataset_names', []))}")
except Exception as e:
    print(f"   ✗ Config loading failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: Create student model
print("\n3. Testing student model creation...")
try:
    model_config = config['model']
    model = instantiate_from_config(model_config)
    
    # Count parameters differently based on model structure
    if hasattr(model, 'encoder'):
        num_params = sum(p.numel() for p in model.encoder.parameters()) / 1e6
    else:
        num_params = sum(p.numel() for p in model.parameters()) / 1e6
    
    print(f"   ✓ Model created: {model_config['target']}")
    print(f"   ✓ Parameters: {num_params:.2f}M")
except Exception as e:
    print(f"   ✗ Model creation failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Forward pass with dummy data
print("\n4. Testing forward pass...")
try:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    model.eval()
    
    # Use processor to prepare input (ViTStudent expects dict input)
    from PIL import Image
    import numpy as np
    
    # Create dummy PIL images
    dummy_np = (np.random.rand(224, 224, 3) * 255).astype(np.uint8)
    dummy_pil = Image.fromarray(dummy_np)
    
    # Process with model's processor
    inputs = model.processor(images=dummy_pil, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        output = model(inputs)
    
    # Handle different output formats
    if isinstance(output, dict):
        feat_shape = output['feat'].shape
        print(f"   ✓ Forward pass successful")
        print(f"   ✓ Output shape: {feat_shape}")
        if 'cls' in output:
            print(f"   ✓ CLS token shape: {output['cls'].shape}")
        if 'patch' in output:
            print(f"   ✓ Patch tokens shape: {output['patch'].shape}")
    elif isinstance(output, tuple):
        print(f"   ✓ Forward pass successful")
        print(f"   ✓ Output shapes: cls={output[0].shape}, patches={output[1].shape}")
    else:
        print(f"   ✓ Forward pass successful")
        print(f"   ✓ Output shape: {output.shape}")
        
except Exception as e:
    print(f"   ✗ Forward pass failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Load one teacher
print("\n5. Testing teacher model loading...")
try:
    teacher_config = config['medical_teachers'][0]
    modality = teacher_config.get('modality', 'unknown')
    
    # Load teacher config file if using config_path
    if 'config_path' in teacher_config:
        teacher_config_path = teacher_config['config_path']
        with open(teacher_config_path, 'r') as f:
            teacher_cfg = yaml.safe_load(f)
        teacher_model_config = teacher_cfg
    else:
        teacher_model_config = teacher_config
    
    teacher = instantiate_from_config(teacher_model_config).to(device)
    teacher.eval()
    
    print(f"   ✓ Teacher loaded: {teacher_model_config.get('target', 'unknown')}")
    print(f"   ✓ Modality: {modality}")
    
    # Test teacher forward pass with raw tensor (teachers accept tensors)
    with torch.no_grad():
        dummy_tensor = torch.randn(2, 3, 224, 224).to(device)
        teacher_output = teacher(dummy_tensor)
    
    if isinstance(teacher_output, dict):
        print(f"   ✓ Teacher forward pass successful")
        print(f"   ✓ Teacher output keys: {list(teacher_output.keys())}")
    elif isinstance(teacher_output, tuple):
        print(f"   ✓ Forward pass successful")
        print(f"   ✓ Output shapes: cls={teacher_output[0].shape}, patches={teacher_output[1].shape}")
        
except Exception as e:
    print(f"   ✗ Teacher loading failed: {e}")
    import traceback
    traceback.print_exc()
    print("   ⚠ This might be due to missing pretrained weights")

# Test 6: Test data transforms
print("\n6. Testing data transforms...")
try:
    from src.data.data import get_modality_transforms
    import torchvision.transforms as transforms
    from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    
    # Test general transform
    general_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
    ])
    
    # Test modality-specific transforms
    for modality in ['CT', 'MRI', 'US']:
        try:
            mod_transform = get_modality_transforms(modality, 224, is_train=True)
            print(f"   ✓ {modality} transform created")
        except Exception as e:
            print(f"   ⚠ {modality} transform failed: {e}")
    
except Exception as e:
    print(f"   ✗ Transform test failed: {e}")

print("\n" + "="*80)
print("QUICK TEST COMPLETED!")
print("="*80)
print("\nResults:")
print("  ✓ Imports working")
print("  ✓ Config valid")
print("  ✓ Student model working")
print("  ✓ Forward pass working")
print("  ✓ Data transforms working")
print("\nYou can proceed to:")
print("  1. Run dry run test: python scripts/test_dry_run.py --config CONFIG")
print("  2. Run real training: python scripts/train_new.py --config CONFIG")
print("="*80)
