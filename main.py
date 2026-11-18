import os
from accelerate import Accelerator
from accelerate.utils import set_seed
from synister.data import ZarrDataset, train_transform, test_transform
from synister.split import split_data
from synister.train import (
    train_one_epoch,
    validate_one_epoch,
    save_checkpoint,
    load_checkpoint,
    load_model_weights,
    get_checkpoint_path,
    store_metrics,
    compute_val_metrics,
)
from synister.inference import (
    run_inference,
    get_epoch_metrics,
)
import logging
from monai.networks.nets import resnet
import numpy as np
from omegaconf import OmegaConf
import pandas as pd
from pathlib import Path
import torch
from torch.utils.data import WeightedRandomSampler
from typing import Union
import typer
from typing import Optional, Annotated
import zarr


# The CLI
app = typer.Typer()


def load_config(cfg: str) -> OmegaConf:
    """
    Load configuration from a file.
    """
    config = OmegaConf.load(cfg)
    return config


def get_classes(cfg: OmegaConf) -> list:
    """
    The neurotransmitter classes, in model output order (alphabetical).

    Uses the full `gt.neurotransmitters` list, so that label indices stay the same
    across datasets even if some neurotransmitters are missing from the ground truth.
    """
    return sorted(cfg.gt.neurotransmitters)


def load_dataset(
    cfg: OmegaConf,
    split: str = "train",
    inference=False,
    class_weights: Union[torch.Tensor, None] = None,
    sample_weights: Optional[str] = None,
    classes: Optional[list] = None,
    metadata_df: Optional[pd.DataFrame] = None,
) -> ZarrDataset:
    """
    Load the dataset based on the configuration.

    Uses the `data` part of the configuration file.
    """
    if metadata_df is None:
        metadata_df = pd.read_feather(cfg.gt[split])
    if classes is None:
        classes = get_classes(cfg)
    transform = train_transform() if split == "train" else test_transform()
    # No class weights for inference
    if inference:
        class_weights = False

    # Open zarr container and dataset
    zarr_container = zarr.open(cfg.data.container, mode="r")
    zarr_array = zarr_container[cfg.data.dataset]

    return ZarrDataset(
        zarr_array=zarr_array,
        metadata_dataframe=metadata_df,
        # Use the neurotransmitter name column; inference locations have no labels
        label_column=None if inference else cfg.gt.nt_name,
        id_column=cfg.gt.point_id,
        shape=(
            cfg.train.input_shape if hasattr(cfg.train, "input_shape") else (80, 80, 80)
        ),
        transform=transform,
        classes=classes,
        class_weights=class_weights,
        sample_weights=sample_weights,
    )


def load_model(cfg: OmegaConf) -> torch.nn.Module:
    """
    Load the model based on the configuration.

    Uses the `model` part of the configuration file.
    """
    model = resnet.ResNet(
        block="basic",
        layers=[3, 4, 6, 3],  # ResNet50 layer configuration
        block_inplanes=resnet.get_inplanes(),
        spatial_dims=len(cfg.data.voxel_size),
        n_input_channels=cfg.get("data.channels", 1),
        num_classes=len(cfg.gt.neurotransmitters),
    )
    return model


def resolve_init_checkpoint(init_from: str, metric: str = "balanced_accuracy") -> Path:
    """
    Find the checkpoint file to initialize a model from.

    `init_from` is either a checkpoint (.pth) file, or the experiment directory of
    another run, in which case its best epoch according to `metric` is used.
    """
    init_from = Path(init_from)
    if init_from.is_file():
        return init_from
    _, epoch = get_epoch_metrics(
        metrics_directory=init_from / "metrics", epoch=None, metric=metric
    )
    return get_checkpoint_path(init_from, epoch)


@app.command()
def split(cfg: str = "config.yaml"):
    cfg = load_config(cfg)
    # Split the data
    train_gt, online_val_gt, val_gt = split_data(
        base=cfg.gt.base,
        val_size=cfg.gt.val_size,
        random_state=cfg.seed,
        body_id=cfg.gt.body_id,
        nt_name=cfg.gt.nt_name,
        neurotransmitters=cfg.gt.neurotransmitters,
        online_val_min_per_nt=cfg.gt.get("online_val_min_per_nt", None),
    )
    # Save the split data
    train_path = Path(cfg.gt.train)
    val_path = Path(cfg.gt.val)
    online_val_path = Path(cfg.gt.online_val)
    train_path.parent.mkdir(parents=True, exist_ok=True)
    val_path.parent.mkdir(parents=True, exist_ok=True)
    online_val_path.parent.mkdir(parents=True, exist_ok=True)
    train_gt.to_feather(train_path)
    val_gt.to_feather(val_path)
    online_val_gt.to_feather(online_val_path)


@app.command()
def train(
    cfg: str = "config.yaml",
    epochs: Optional[int] = None,
    resume: Annotated[Optional[bool], typer.Option("--resume/--restart")] = True,
    init_from: Optional[str] = None,
    init_metric: str = "balanced_accuracy",
):
    """
    Train the model based on the configuration.

    Use `--init-from` (or `train.init_from` in the config) to fine-tune from another model:
    either a checkpoint (.pth) file, or another experiment directory, whose best epoch
    by `--init-metric` is used. Only the model weights are loaded; the optimizer and epoch
    count start fresh. If this experiment already has checkpoints, training resumes from
    them instead (use `--restart` to start over from `--init-from`).
    """
    config = load_config(cfg)
    if init_from is not None:
        # Record it in the config, which is saved to the experiment directory
        config.train.init_from = init_from
    init_from = config.train.get("init_from", None)
    # Initialize accelerator
    set_seed(config.seed)
    # Logging directory
    logging_dir = Path(config.experiment_dir) / "logs"
    logging_dir.mkdir(parents=True, exist_ok=True)
    accelerator = Accelerator(log_with="tensorboard", project_dir=logging_dir)
    dataset = load_dataset(
        config,
        split="train",
        class_weights=config.train.get("class_weights", True),
        sample_weights=config.train.get("sample_weights", None),
    )
    samples_per_epoch = config.train.get("samples_per_epoch", len(dataset))
    val_dataset = load_dataset(config, split="online_val")
    # Dataloaders
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.train.batch_size,
        sampler=WeightedRandomSampler(
            dataset.sample_weights if dataset.sample_weights is not None else None,
            num_samples=samples_per_epoch,
            replacement=True,
        ),
        pin_memory=True,
        num_workers=config.train.get("num_workers", 12),
    )
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config.validate.batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=config.validate.get("num_workers", 12),
        drop_last=False,
    )
    # Initialize model, optimizer
    model = load_model(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.train.learning_rate)

    if not resume and accelerator.is_main_process:
        # Delete the metrics folder and start fresh
        metrics_path = Path(config.experiment_dir) / "metrics"
        if metrics_path.exists():
            for file in metrics_path.glob("*.txt"):
                file.unlink()
            for file in metrics_path.glob("*.csv"):
                file.unlink()
            logging.info(f"Deleted existing metrics in {metrics_path}")
        # Delete the checkpoints folder and start fresh
        checkpoints_path = Path(config.experiment_dir) / "checkpoints"
        if checkpoints_path.exists():
            for file in checkpoints_path.glob("*.pth"):
                file.unlink()
            logging.info(f"Deleted existing checkpoints in {checkpoints_path}")

    # Load the latest checkpoint and
    # resume training.
    model, optimizer, start_epoch = load_checkpoint(
        model, optimizer, config.experiment_dir
    )
    # Otherwise, initialize the model from another run for fine-tuning
    if start_epoch == 0 and init_from is not None:
        model = load_model_weights(model, resolve_init_checkpoint(init_from, init_metric))

    # Prepare model and optimizer with accelerator
    model, optimizer, dataloader, val_dataloader = accelerator.prepare(
        model, optimizer, dataloader, val_dataloader
    )

    # Losses
    if config.train.get("use_class_weights", True):
        class_weights = dataset.weights.to(accelerator.device)
        loss_fn = torch.nn.CrossEntropyLoss(
            weight=class_weights
        )  # Use class weights to account for class imbalance
    else:
        loss_fn = torch.nn.CrossEntropyLoss()
    val_loss_fn = torch.nn.CrossEntropyLoss(weight=None)  # No weight for validation

    # Training loop
    if epochs is None:
        epochs = config.train.epochs

    # Save the config to the logging directory
    if accelerator.is_main_process:
        experiment_dir = Path(config.experiment_dir)
        experiment_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(config, experiment_dir / "config.yaml")

    # initialize trackers
    if accelerator.is_main_process:
        accelerator.init_trackers("malecns")
        # Log one batch of the training data as an example (for visualization in TensorBoard)
        example_batch = next(iter(dataloader))
        accelerator.log(
            {
                "train/images": example_batch[0],
                "train/labels": example_batch[1],
            },
            step=0,
        )
    for epoch in range(start_epoch, epochs):
        epoch_loss, batch = train_one_epoch(
            epoch, model, dataloader, optimizer, loss_fn, accelerator
        )
        epoch_val_loss, predictions, targets = validate_one_epoch(
            epoch, model, val_dataloader, val_loss_fn, accelerator, config
        )
        if accelerator.is_main_process:
            accuracy, balanced_accuracy, confusion_matrix = compute_val_metrics(
                predictions, targets, config
            )
            store_metrics(
                epoch,
                epoch_loss=epoch_loss,
                epoch_val_loss=epoch_val_loss,
                accuracy=accuracy,
                balanced_accuracy=balanced_accuracy,
                confusion_matrix=confusion_matrix,
                config=config,
            )
            # Log the results to tensorboard?
            accelerator.log(
                {
                    "train/loss": epoch_loss,
                    "val/loss": epoch_val_loss,
                    "val/accuracy": accuracy,
                    "val/balanced_accuracy": balanced_accuracy,
                },
                step=epoch,
            )
            # Save the model checkpoint
            save_checkpoint(model, optimizer, epoch, config)
            # Save sample images from the last batch to zarr file for visualization
            sample_zarr_path = Path(config.experiment_dir) / "samples.zarr"
            sample_zarr = zarr.open(sample_zarr_path, mode="a")
            sample_zarr[f"images_{epoch + 1}"] = batch[0].cpu().numpy()
            sample_zarr[f"labels_{epoch + 1}"] = batch[1].cpu().numpy()


@app.command()
def report(cfg: str = "config.yaml", epoch: int = None, metric="balanced_accuracy"):
    """
    Report the results of the training.

    This reads through the metrics files and prints the results.
    """
    config = load_config(cfg)
    # Load the metrics
    metrics_path = Path(config.experiment_dir) / "metrics"
    metrics, epoch = get_epoch_metrics(
        metrics_directory=metrics_path, epoch=epoch, metric=metric
    )
    print(f"Results for epoch {epoch}:")
    for name, value in metrics.items():
        print(f"\t- {name}: {value}")
    # Get the confusion matrix from the file
    confusion_matrix = np.loadtxt(metrics_path / f"confusion_matrix_epoch_{epoch}.txt")
    print()
    print("Confusion Matrix:")
    print(confusion_matrix)
    return


@app.command()
def inference(
    locations_file: str,
    cfg: str = "config.yaml",
    epoch: int = None,
    output: str = "predictions.feather",
    start_index: int = 0,
    end_index: Optional[int] = None,
    metric: str = "balanced_accuracy",
):
    """
    Run inference on the model using the configuration.

    Can be used in parallel by multiple processes by setting the `start_index` and `end_index` parameters.
    In that case, make sure to also set the `output` file to a unique name for each process, otherwise they will overwrite each other.

    Arguments:
        locations_file: Path to the file containing locations for inference.
        This should be a feather file with at least 'x', 'y', 'z' columns.
        cfg: Path to the configuration file.
        epoch: Optional; if provided, will use the model from this epoch.
        output: Path to save the predictions to. Defaults to 'predictions.feather'.
            This will save the predictions in a feather file with 'x', 'y', 'z', and one column for each neurotransmitter class (softmax probabilities).
            It will also include a 'predicted_neurotransmitter' column.
        start_index: Optional; start index for the locations to process.
        end_index: Optional; end index for the locations to process. If not provided, will process all locations.
    """
    config = load_config(cfg)
    set_seed(config.seed)
    # Set up the accelerator
    accelerator = Accelerator()
    # Load the dataframe
    locations_df = pd.read_feather(locations_file)
    # Select a subset:
    if end_index is not None:
        locations_df = locations_df.iloc[start_index:end_index]
    else:
        locations_df = locations_df.iloc[start_index:]
    # Load the dataset
    dataset = load_dataset(config, split="test", inference=True, metadata_df=locations_df)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.inference.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )

    model = load_model(config)
    # Load the model from the specified epoch
    _, epoch = get_epoch_metrics(
        metrics_directory=Path(config.experiment_dir) / "metrics",
        epoch=epoch,
        metric=metric,
    )
    model = load_model_weights(model, get_checkpoint_path(config.experiment_dir, epoch))
    # Prepare the model and data with the accelerator
    model, dataloader = accelerator.prepare(model, dataloader)
    # Run inference
    run_inference(
        model=model,
        dataloader=dataloader,
        output=output,
        config=config,
        locations_df=locations_df,
    )


@app.command()
def merge(
    input_filenames: list[str] = typer.Argument(help="List of feather files to merge"),
    output_filename="merged_inference_results.feather",
):
    """
    Merge multiple feather files into a single DataFrame and save it as a feather file.
    This is useful for combining results from multiple or distributed inference runs.

    Args:
        filenames (list of str): List of paths to the feather files to merge.
    """
    # Read and concatenate all DataFrames from the provided filenames
    if input_filenames is None:
        raise ValueError("Please provide a list of input filenames to merge.")
    dataframes = [pd.read_feather(filename) for filename in input_filenames]
    merged_df = pd.concat(dataframes, ignore_index=True)

    # Save the merged DataFrame to a new feather file
    merged_df.to_feather(output_filename)
    print(f"Merged results saved to {output_filename}")


if __name__ == "__main__":
    # Set logging level
    logging.basicConfig(level=logging.INFO)
    app()
