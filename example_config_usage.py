#!/usr/bin/env python3
"""
Example script showing how to load and use the new simplified configuration.
"""

import argparse
from omegaconf import OmegaConf
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Example configuration usage")
    parser.add_argument(
        "--config", type=str, default="config.yaml", help="Path to configuration file"
    )
    args = parser.parse_args()

    # Load configuration
    cfg = OmegaConf.load(args.config)

    print("=== Configuration Loaded Successfully ===")
    print(f"Data container: {cfg.data.container}")
    print(f"Model type: {cfg.model.type}")
    print(f"Number of transmitters: {cfg.gt.num_transmitters}")
    print(f"Training iterations: {cfg.train.num_iterations}")
    print(f"Batch size: {cfg.train.batch_size}")

    print("\n=== Model Configuration ===")
    if cfg.model.type == "vgg":
        print(f"VGG input size: {cfg.model.vgg.input_size}")
        print(f"VGG fmaps: {cfg.model.vgg.fmaps}")
    elif cfg.model.type == "efficient_net":
        print(f"EfficientNet name: {cfg.model.efficient_net.name}")
        print(f"Spatial dims: {cfg.model.efficient_net.spatial_dims}")

    print("\n=== Data Paths ===")
    print(f"Ground truth base: {cfg.gt.base}")
    print(f"Training data: {cfg.gt.train}")
    print(f"Validation data: {cfg.gt.val}")

    # Example: Access nested configuration
    voxel_size = cfg.data.voxel_size
    print(f"\nVoxel size: {voxel_size}")

    # Example: Modify configuration programmatically
    cfg.train.batch_size = 16
    print(f"Modified batch size: {cfg.train.batch_size}")

    # Example: Save modified configuration
    output_path = "config_modified.yaml"
    OmegaConf.save(cfg, output_path)
    print(f"Configuration saved to: {output_path}")


if __name__ == "__main__":
    main()
