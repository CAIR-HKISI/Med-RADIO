#!/usr/bin/env python3
"""Inspect checkpoint file structure without loading into model."""

import sys
import torch

def inspect_checkpoint(checkpoint_path):
    """Load and display checkpoint structure."""
    print(f"Loading checkpoint from: {checkpoint_path}")
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        print(f"✓ Checkpoint loaded successfully\n")
    except Exception as e:
        print(f"✗ Failed to load checkpoint: {e}")
        return
    
    # Top-level structure
    print("=" * 80)
    print("TOP-LEVEL KEYS:")
    print("=" * 80)
    for key in checkpoint.keys():
        value = checkpoint[key]
        if isinstance(value, dict):
            print(f"  {key}: dict with {len(value)} keys")
        elif isinstance(value, (int, float, str)):
            print(f"  {key}: {value}")
        else:
            print(f"  {key}: {type(value)}")
    
    # Model state dict
    if 'model' in checkpoint:
        print("\n" + "=" * 80)
        print("MODEL STATE DICT (first 20 keys):")
        print("=" * 80)
        model_keys = list(checkpoint['model'].keys())
        for i, key in enumerate(model_keys[:20]):
            shape = checkpoint['model'][key].shape if hasattr(checkpoint['model'][key], 'shape') else 'N/A'
            print(f"  {i+1}. {key}: {shape}")
        
        if len(model_keys) > 20:
            print(f"  ... ({len(model_keys) - 20} more keys)")
        
        # Analyze key prefixes
        print("\n" + "=" * 80)
        print("KEY PREFIX ANALYSIS:")
        print("=" * 80)
        prefixes = {}
        for key in model_keys:
            parts = key.split('.')
            if len(parts) > 0:
                prefix = parts[0]
                if prefix not in prefixes:
                    prefixes[prefix] = 0
                prefixes[prefix] += 1
        
        for prefix, count in sorted(prefixes.items(), key=lambda x: x[1], reverse=True):
            print(f"  {prefix}.* : {count} parameters")
        
        # Check for common wrapper prefixes
        print("\n" + "=" * 80)
        print("WRAPPER PREFIX CHECK:")
        print("=" * 80)
        
        has_orig_mod = any(k.startswith('_orig_mod.') for k in model_keys)
        has_module = any(k.startswith('module.') for k in model_keys)
        
        print(f"  Has '_orig_mod.' prefix: {has_orig_mod}")
        print(f"  Has 'module.' prefix: {has_module}")
    
    # Optimizer state
    if 'optimizer' in checkpoint:
        print("\n" + "=" * 80)
        print("OPTIMIZER STATE:")
        print("=" * 80)
        opt_state = checkpoint['optimizer']
        if isinstance(opt_state, dict):
            for key in opt_state.keys():
                value = opt_state[key]
                if isinstance(value, dict):
                    print(f"  {key}: dict with {len(value)} keys")
                else:
                    print(f"  {key}: {type(value)}")
    
    # Training metadata
    print("\n" + "=" * 80)
    print("TRAINING METADATA:")
    print("=" * 80)
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  Global step: {checkpoint.get('global_step', 'N/A')}")
    print(f"  Best metric: {checkpoint.get('best_metric', 'N/A')}")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inspect_checkpoint.py <checkpoint_path>")
        sys.exit(1)
    
    inspect_checkpoint(sys.argv[1])
