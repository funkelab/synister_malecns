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
from synister.cluster import (
    partition_bounds,
    partition_output,
    partition_glob,
    array_job_command,
    dependent_job_command,
    submit,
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
import shlex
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


def log_out_of_bounds(dataset: ZarrDataset):
    """Log how many locations are too close to the border of the volume for a full crop."""
    num_out_of_bounds = dataset.num_out_of_bounds()
    if num_out_of_bounds > 0:
        logging.warning(
            f"{num_out_of_bounds} of {len(dataset)} locations are close to the border "
            "of the volume; their crops are padded by reflection."
        )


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
    num_partitions: int = 1,
    partition_id: int = 1,
    output_dir: Optional[str] = None,
    skip_existing: bool = False,
    num_workers: Optional[int] = None,
):
    """
    Run inference on the model using the configuration.

    Can be used in parallel by multiple processes by setting the `start_index` and `end_index` parameters.
    In that case, make sure to also set the `output` file to a unique name for each process, otherwise they will overwrite each other.

    Alternatively, set `num_partitions` and `partition_id` to process one of
    `num_partitions` equal parts of the locations, and `output_dir` to save it to a file
    named after the partition in that directory. This is what `submit-inference` uses
    to distribute inference over a cluster.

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
        num_partitions: Optional; number of parts to divide the locations into.
        partition_id: Optional; which part to process, from 1 to `num_partitions`.
        output_dir: Optional; directory to save the predictions of the partition to,
            instead of to `output`.
        skip_existing: Do nothing if the output file already exists.
        num_workers: Optional; number of data loading workers.
            Defaults to `inference.num_workers` in the configuration, or 12.
    """
    config = load_config(cfg)
    set_seed(config.seed)
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        output = partition_output(output_dir, num_partitions, partition_id)
    if skip_existing and Path(output).exists():
        logging.info(f"{output} already exists; skipping.")
        return
    # Set up the accelerator
    accelerator = Accelerator()
    # Load the dataframe
    locations_df = pd.read_feather(locations_file)
    # Select a subset:
    if num_partitions > 1:
        if start_index != 0 or end_index is not None:
            raise ValueError("Use either partitions or start and end indices, not both.")
        start_index, end_index = partition_bounds(
            len(locations_df), num_partitions, partition_id
        )
        logging.info(
            f"Partition {partition_id} of {num_partitions}: "
            f"locations {start_index} to {end_index}"
        )
    if end_index is not None:
        locations_df = locations_df.iloc[start_index:end_index]
    else:
        locations_df = locations_df.iloc[start_index:]
    # Load the dataset
    dataset = load_dataset(config, split="test", inference=True, metadata_df=locations_df)
    log_out_of_bounds(dataset)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.inference.batch_size,
        shuffle=False,
        num_workers=(
            num_workers
            if num_workers is not None
            else config.inference.get("num_workers", 12)
        ),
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
    # Run inference; only complete files get the name of the output
    temporary_output = Path(f"{output}.tmp")
    run_inference(
        model=model,
        dataloader=dataloader,
        output=temporary_output,
        config=config,
        locations_df=locations_df,
    )
    temporary_output.replace(output)
    logging.info(f"Predictions saved to {output}")


@app.command()
def submit_inference(
    locations_file: str,
    num_jobs: int = typer.Option(..., help="Number of cluster jobs to divide the locations over"),
    output_dir: str = typer.Option(..., help="Directory for the predictions and logs"),
    cfg: str = "config.yaml",
    epoch: int = None,
    metric: str = "balanced_accuracy",
    merge_results: Annotated[bool, typer.Option("--merge/--no-merge")] = True,
    queue: str = "gpu_rtx6000",
    project: Optional[str] = "flyem",
    cores: int = 6,
    gpus: int = 1,
    max_concurrent: Optional[int] = None,
    merge_cores: int = 4,
    merge_queue: Optional[str] = None,
    job_name: str = "nt_inference",
    dry_run: bool = False,
):
    """
    Run inference over all locations of a file, distributed over an LSF cluster.

    Submits an array job of `num_jobs` tasks, each running `inference` on one of
    `num_jobs` equal parts of the locations, followed by a job that merges their
    predictions into <output_dir>/predictions.feather once all of them succeeded.

    All tasks use the same epoch, which is selected when submitting: the best one
    according to the online validation `metric`, unless `epoch` is given.

    Partitions whose predictions already exist in `output_dir` are skipped, so this
    can be run again with the same arguments to redo only the tasks that failed.

    Arguments:
        locations_file: Path to the file containing locations for inference.
            This should be a feather file with at least 'x', 'y', 'z' columns.
        num_jobs: Number of cluster jobs to divide the locations over.
        output_dir: Directory for the predictions; logs go to <output_dir>/logs.
        cfg: Path to the configuration file.
        epoch: Optional; if provided, will use the model from this epoch.
        metric: Online validation metric used to select the best epoch.
        merge_results: Whether to also submit the job that merges the predictions.
        queue: Cluster queue for the inference tasks.
        project: Optional; cluster project to bill.
        cores: Number of cores per inference task, also used as the number of
            data loading workers.
        gpus: Number of GPUs per inference task.
        max_concurrent: Optional; maximum number of tasks running at the same time.
        merge_cores: Number of cores (which sets the memory) of the merge job.
        merge_queue: Optional; cluster queue for the merge job (default queue if not set).
        job_name: Name of the cluster jobs.
        dry_run: Only print the `bsub` commands, without submitting anything.
    """
    config = load_config(cfg)
    repository = Path(__file__).resolve().parent
    locations_file = Path(locations_file).resolve()
    cfg = Path(cfg).resolve()
    output_dir = Path(output_dir).resolve()
    log_dir = output_dir / "logs"
    if not locations_file.exists():
        raise FileNotFoundError(f"Locations file {locations_file} does not exist.")
    if num_jobs < 1:
        raise ValueError("The number of jobs has to be at least 1.")

    # Select the epoch now, so that all tasks use the same model
    _, epoch = get_epoch_metrics(
        metrics_directory=Path(config.experiment_dir) / "metrics",
        epoch=epoch,
        metric=metric,
    )
    checkpoint = get_checkpoint_path(config.experiment_dir, epoch)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint {checkpoint} does not exist.")
    print(f"Using the model of epoch {epoch}: {checkpoint}")

    if not dry_run:
        log_dir.mkdir(parents=True, exist_ok=True)

    run = f"cd {shlex.quote(str(repository))} && pixi run python main.py"
    # $LSB_JOBINDEX is the (1-based) index of the task in the array job
    inference_command = (
        f"{run} inference {shlex.quote(str(locations_file))}"
        f" --cfg {shlex.quote(str(cfg))} --epoch {int(epoch)}"
        f" --num-partitions {num_jobs} --partition-id $LSB_JOBINDEX"
        f" --output-dir {shlex.quote(str(output_dir))}"
        f" --skip-existing --num-workers {cores}"
    )
    job_id = submit(
        array_job_command(
            inference_command,
            job_name=job_name,
            num_jobs=num_jobs,
            log_dir=log_dir,
            queue=queue,
            cores=cores,
            gpus=gpus,
            project=project,
            max_concurrent=max_concurrent,
        ),
        dry_run=dry_run,
        placeholder="<id of the array job>",
    )
    if merge_results:
        merged = output_dir / "predictions.feather"
        # The pattern is expanded on the cluster node, in the order of the partitions
        merge_command = (
            f"{run} merge {partition_glob(output_dir, num_jobs)}"
            f" --output-filename {shlex.quote(str(merged))}"
            f" --expected-num-files {num_jobs}"
        )
        submit(
            dependent_job_command(
                merge_command,
                job_name=f"{job_name}_merge",
                depends_on=job_id,
                log_dir=log_dir,
                cores=merge_cores,
                queue=merge_queue,
                project=project,
            ),
            dry_run=dry_run,
        )
        print(f"Merged predictions will be saved to {merged}")


def classification_metrics(true_names, predicted_names, classes: list, config):
    """
    Overall metrics, per-class metrics and confusion matrix for predicted class names.
    """
    targets = pd.Categorical(true_names, categories=classes).codes
    predicted = pd.Categorical(predicted_names, categories=classes).codes
    accuracy, balanced_accuracy, confusion_matrix = compute_val_metrics(
        predicted, targets, config
    )
    # Rows of the confusion matrix are the true classes
    support = confusion_matrix.sum(axis=1)
    num_predicted = confusion_matrix.sum(axis=0)
    correct = np.diag(confusion_matrix)
    per_class = pd.DataFrame(
        {
            "support": support,
            # NaN for classes that are absent from the data / never predicted
            "recall": correct / np.where(support > 0, support, np.nan),
            "precision": correct / np.where(num_predicted > 0, num_predicted, np.nan),
        },
        index=pd.Index(classes, name="neurotransmitter"),
    )
    confusion_df = pd.DataFrame(confusion_matrix, index=classes, columns=classes)
    confusion_df.index.name = "true \\ predicted"
    scalars = {
        "num_samples": len(targets),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
    }
    return scalars, per_class, confusion_df


def aggregate_by_neuron(
    results: pd.DataFrame, body_id: str, nt_name: str, classes: list
) -> pd.DataFrame:
    """
    Aggregate synapse predictions into one prediction per neuron (body).

    `results` has one row per synapse, with the body id, the ground truth label,
    `predicted_neurotransmitter` and one probability column per class.

    Two predictions are made per neuron:
        - `predicted_majority_vote`: the class predicted for most of its synapses
          (`vote_fraction` is the fraction of synapses with that class). Ties are
          broken by the mean probability.
        - `predicted_mean_probability`: the class with the highest probability,
          averaged over its synapses.

    The ground truth label is NaN for neurons with more than one label.
    """
    grouped = results.groupby(body_id)
    mean_probabilities = grouped[classes].mean()
    votes = (
        pd.crosstab(results[body_id], results["predicted_neurotransmitter"])
        .reindex(index=mean_probabilities.index, columns=classes, fill_value=0)
    )
    num_synapses = votes.sum(axis=1)
    # Mean probabilities are at most 1, so they only matter for tied vote counts
    majority_vote = (votes + 0.5 * mean_probabilities).idxmax(axis=1)
    labels = grouped[nt_name].first().where(grouped[nt_name].nunique() == 1)
    if labels.isna().any():
        logging.warning(
            f"{labels.isna().sum()} neurons have more than one ground truth label; "
            "they are excluded from the neuron-level metrics."
        )
    neurons = pd.DataFrame(
        {
            nt_name: labels,
            "num_synapses": num_synapses,
            "predicted_majority_vote": majority_vote,
            "vote_fraction": votes.max(axis=1) / num_synapses,
            "predicted_mean_probability": mean_probabilities.idxmax(axis=1),
        }
    )
    neurons = neurons.join(mean_probabilities.add_prefix("mean_probability_"))
    return neurons.reset_index()


@app.command()
def evaluate(
    cfg: str = "config.yaml",
    split: str = "val",
    epoch: int = None,
    metric: str = "balanced_accuracy",
    output_dir: Optional[str] = None,
    predictions: Optional[str] = None,
    min_synapses: int = 1,
):
    """
    Compute performance metrics on a held-out, labelled split (by default `gt.val`).

    Metrics are computed per synapse and per neuron (body), where the synapses of a
    neuron are aggregated by majority vote, and by their mean probability.

    Uses the checkpoint of the best epoch according to the online validation `metric`,
    unless `epoch` is given. Predictions, metrics and the confusion matrix are saved
    to `output_dir` (default: <experiment_dir>/eval).

    Arguments:
        cfg: Path to the configuration file.
        split: Which ground truth file in the `gt` section of the config to evaluate on.
        epoch: Optional; if provided, will use the model from this epoch.
        metric: Online validation metric used to select the best epoch.
        output_dir: Where to save the results. Defaults to <experiment_dir>/eval.
        predictions: Optional; an existing predictions file for this split, as written by
            `inference` (possibly distributed and then combined with `merge`). If given,
            the model is not run, and metrics are computed from these predictions.
        min_synapses: Only neurons with at least this many synapses in the split are
            included in the neuron-level metrics. All neurons are saved to the
            per-neuron predictions file, so this can also be thresholded afterwards.
    """
    config = load_config(cfg)
    set_seed(config.seed)
    classes = get_classes(config)
    point_id, nt_name = config.gt.point_id, config.gt.nt_name
    gt_df = pd.read_feather(config.gt[split])
    unknown = set(gt_df[nt_name]) - set(classes)
    if unknown:
        raise ValueError(f"Labels {unknown} not found in classes {classes}.")

    # Select the epoch: the best one on the online validation set, unless specified
    _, epoch = get_epoch_metrics(
        metrics_directory=Path(config.experiment_dir) / "metrics",
        epoch=epoch,
        metric=metric,
    )
    output_dir = Path(
        output_dir if output_dir is not None else Path(config.experiment_dir) / "eval"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{split}_epoch_{epoch}"

    if predictions is None:
        accelerator = Accelerator()
        dataset = load_dataset(config, split=split, inference=True, metadata_df=gt_df)
        log_out_of_bounds(dataset)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.validate.batch_size,
            shuffle=False,
            num_workers=config.validate.get("num_workers", 12),
            pin_memory=True,
            drop_last=False,
        )
        model = load_model(config)
        model = load_model_weights(
            model, get_checkpoint_path(config.experiment_dir, epoch)
        )
        model, dataloader = accelerator.prepare(model, dataloader)
        predictions = output_dir / f"{prefix}_predictions.feather"
        run_inference(
            model=model,
            dataloader=dataloader,
            output=predictions,
            config=config,
            locations_df=gt_df,
        )
    else:
        logging.info(
            f"Using existing predictions from {predictions}; "
            f"make sure they were generated with the model of epoch {epoch}."
        )

    # Match the predictions to the ground truth labels on the point id
    body_id = config.gt.get("body_id", None)
    has_bodies = body_id is not None and body_id in gt_df.columns
    gt_columns = [point_id, nt_name] + ([body_id] if has_bodies else [])
    if gt_df[point_id].duplicated().any():
        raise ValueError(f"Duplicate '{point_id}' values in the '{split}' ground truth.")
    pred_df = pd.read_feather(predictions)
    # Use the same dtype for the ids on both sides: merging e.g. int64 with uint64 ids
    # goes through float64 in pandas, where large ids collide and rows get duplicated.
    pred_df[point_id] = pred_df[point_id].astype(gt_df[point_id].dtype)
    pred_df = pred_df.drop_duplicates(subset=point_id)
    results = gt_df[gt_columns].merge(
        pred_df[[point_id, "predicted_neurotransmitter"] + classes],
        on=point_id,
        how="inner",
        validate="one_to_one",
    )
    if len(results) != len(gt_df):
        raise ValueError(
            f"Predictions cover {len(results)} of the {len(gt_df)} locations in the "
            f"'{split}' split; metrics need predictions for all of them."
        )

    summary = []  # one row of overall metrics per level
    reports = []  # (title, per-class metrics, confusion matrix)

    def add_metrics(level, title, true_names, predicted_names):
        scalars, per_class, confusion_df = classification_metrics(
            true_names, predicted_names, classes, config
        )
        summary.append({"level": level, "split": split, "epoch": epoch, **scalars})
        per_class.to_csv(output_dir / f"{prefix}_{level}_per_class_metrics.csv")
        confusion_df.to_csv(output_dir / f"{prefix}_{level}_confusion_matrix.csv")
        reports.append((title, scalars, per_class, confusion_df))

    # Synapse level
    add_metrics(
        "synapse", "Per synapse", results[nt_name], results["predicted_neurotransmitter"]
    )

    # Neuron level
    if has_bodies:
        neurons = aggregate_by_neuron(results, body_id, nt_name, classes)
        neurons.to_csv(output_dir / f"{prefix}_neuron_predictions.csv", index=False)
        # Only neurons with a single ground truth label and enough synapses are scored
        scored = neurons[
            neurons[nt_name].notna() & (neurons["num_synapses"] >= min_synapses)
        ]
        logging.info(
            f"Scoring {len(scored)} of {len(neurons)} neurons "
            f"(at least {min_synapses} synapses, unambiguous ground truth)."
        )
        if len(scored) > 0:
            add_metrics(
                "neuron_majority_vote",
                f"Per neuron, majority vote of its synapses (>= {min_synapses} synapses)",
                scored[nt_name],
                scored["predicted_majority_vote"],
            )
            add_metrics(
                "neuron_mean_probability",
                f"Per neuron, mean probability over its synapses (>= {min_synapses} synapses)",
                scored[nt_name],
                scored["predicted_mean_probability"],
            )
    else:
        logging.warning(
            f"No body id column ('{body_id}') in the '{split}' ground truth; "
            "skipping neuron-level metrics."
        )

    pd.DataFrame(summary).to_csv(output_dir / f"{prefix}_metrics.csv", index=False)

    # Report
    print(f"Results on '{split}' for epoch {epoch}:")
    for title, scalars, per_class, confusion_df in reports:
        print()
        print(f"=== {title} ({scalars['num_samples']} samples) ===")
        print(f"\t- accuracy: {scalars['accuracy']}")
        print(f"\t- balanced_accuracy: {scalars['balanced_accuracy']}")
        print()
        print(per_class.to_string())
        print()
        print("Confusion Matrix (rows: true, columns: predicted):")
        print(confusion_df.to_string())
    print()
    print(f"Results saved to {output_dir}")


@app.command()
def merge(
    input_filenames: list[str] = typer.Argument(help="List of feather files to merge"),
    output_filename="merged_inference_results.feather",
    expected_num_files: Optional[int] = None,
):
    """
    Merge multiple feather files into a single DataFrame and save it as a feather file.
    This is useful for combining results from multiple or distributed inference runs.

    Args:
        filenames (list of str): List of paths to the feather files to merge.
        expected_num_files: Optional; fail if a different number of files is given.
    """
    # Read and concatenate all DataFrames from the provided filenames
    if input_filenames is None:
        raise ValueError("Please provide a list of input filenames to merge.")
    if expected_num_files is not None and len(input_filenames) != expected_num_files:
        raise ValueError(
            f"Expected {expected_num_files} files to merge, got {len(input_filenames)}."
        )
    dataframes = [pd.read_feather(filename) for filename in input_filenames]
    merged_df = pd.concat(dataframes, ignore_index=True)

    # Save the merged DataFrame to a new feather file
    merged_df.to_feather(output_filename)
    print(f"Merged results saved to {output_filename}")


if __name__ == "__main__":
    # Set logging level
    logging.basicConfig(level=logging.INFO)
    app()
