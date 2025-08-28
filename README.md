# Male CNS
This repository holds the necessary scripts and instructions to train Neurotransmitter prediction on the MaleCNS volume.

The contents of the `scripts` directory are detailed below, and determine what can be used to replicate our results.
These will be kept as fixed as possible, once defined.
As of 2025-02-04 the following scripts are still under active development:
- `03_inference.py`

The `notebooks` directory contains benchmarks and test that may have breaking changes at any moment.

## Setup
This has been tested on a Linux machine.

Install [`pixi`](https://pixi.sh/v0.22.0/).
To run a script: `pixi run python scripts/<script_name.py>`

## Configuration
All configuration is managed through a single YAML file: `config.yaml`. This file contains all the necessary settings for data paths, model parameters, training configuration, and inference settings.

To modify the setup for your own purposes, edit the values in `config.yaml`. The configuration uses OmegaConf for loading and validation.

### Configuration Sections:
- `data`: Data source configuration (container, dataset, voxel size)
- `gt`: Ground truth data paths and column names
- `model`: Model type and parameters (supports VGG and EfficientNet)
- `train`: Training hyperparameters
- `validate`: Validation/inference settings
- `infer`: Full brain-wide inference configuration

### Example Usage:
See `example_config_usage.py` for a complete example of how to load and use the configuration in your scripts.

```bash
python example_config_usage.py --config config.yaml
```

### Migration from Hydra
The old Hydra-based configuration has been moved to `config_hydra_backup/` for reference. The new system is simpler and removes the complexity of Hydra's composition system while maintaining all functionality.

## `01_split_data.py`
The purpose of this script is to create train/val splits for training a model to predict neurortansmitter type from a volume cropped around a synapse.

To avoid leaking information, we split the data along body IDs, ensuring that no body ID appears in both the training and validation sets.
We then split the body IDs, stratified by neurotransmitter type, into training and validation sets.

We propagate this split to the synapses.
The split is reproducible, as we set a random seed.

### Usage:
```bash
pixi run python scripts/01_split_data.py --config config.yaml
```

Some things to keep in mind:
    - While the final (synapse) data is not perfectly stratified by type, it is close enough for our purposes.
    - The dataset is heavily imbalanced; for example the "nitric oxide" neurotransmitter only has 4 neurons total. Only one of them is in the validation set.
    - We are assuming Dale's law.

Design decisions:
    - The neurotransmitters included as of 2025-01-16 are acetylcholine, dopamine, gaba, glutamate, histamine, octopamine and serotonin
    - The ground truth data used as of 2025-01-16 comes from [this repository](https://github.com/funkelab/drosophila_neurotransmitters), and was filtered by confidence level 3. The notebook used for filtering can be found in `notebooks/construct-malecns-neurotransmitter-groundtruth.ipynb`

## `02_train.py`
This training script uses `gunpowder` to train the classifier.

As of 2025-01-16, the classifier trained was a 3D VGG model as implemented [here](https://github.com/funkelab/funlib.learn.torch).

### Usage:
```bash
pixi run python scripts/02_train.py --config config.yaml
```

## `03_inference.py`
This script is used to both validate the results of a trained checkpoint and to run inference brain-wide.

### Usage:
```bash
# For validation
pixi run python scripts/03_inference.py --config config.yaml

# For full brain-wide inference
pixi run python scripts/03_inference.py --config config.yaml --full_inference

# For distributed inference
pixi run python scripts/03_inference.py --config config.yaml --num_partitions 10 --partition_id 1 --output_dir /path/to/output
```

## References
[VNC](https://elifesciences.org/reviewed-preprints/97769#s2)
[Optic Lobe](https://pmc.ncbi.nlm.nih.gov/articles/PMC11042306/pdf/nihpp-2024.04.16.589741v2.pdf)
[FAFB, HemiBrain](https://www.cell.com/cell/fulltext/S0092-8674(24)00307-6)
[Ground truth](https://github.com/funkelab/drosophila_neurotransmitters)

