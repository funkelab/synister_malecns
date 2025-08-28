"""
Get hyperparameters from configuration file with OmegaConf.
"""

import argparse
from omegaconf import OmegaConf
from pprint import pprint


def test_config():
    parser = argparse.ArgumentParser(description="Test configuration loading")
    parser.add_argument(
        "--config",
        type=str,
        default="../config.yaml",
        help="Path to configuration file",
    )
    args = parser.parse_args()

    # Load and print configuration
    cfg = OmegaConf.load(args.config)
    print("Configuration loaded successfully:")
    pprint(OmegaConf.to_yaml(cfg))


if __name__ == "__main__":
    test_config()
