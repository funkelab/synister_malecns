import logging
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm
import zarr
import argparse
from omegaconf import OmegaConf
from torch import nn
from monai.networks.nets import EfficientNetBN
from funlib.learn.torch.models import Vgg3D


def create_model(model_config, gt_config):
    """Create model based on configuration."""
    model_type = model_config.type

    if model_type == "vgg":
        config = model_config.vgg
        return Vgg3D(
            input_size=config.input_size,
            fmaps=config.fmaps,
            downsample_factors=[tuple(df) for df in config.downsample_factors],
            output_classes=gt_config.num_transmitters,
        )
    elif model_type == "efficient_net":
        config = model_config.efficient_net
        return EfficientNetBN(
            model_name=config.name,
            pretrained=config.pretrained,
            spatial_dims=config.spatial_dims,
            in_channels=config.in_channels,
            num_classes=gt_config.num_transmitters,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


class ZarrDataset(torch.utils.data.Dataset):
    def __init__(self, zarr_array, locations, ids, shape=(64, 64, 64), transform=None):
        self.zarr_array = zarr_array
        self.locations = locations
        self.ids = ids
        assert len(locations) == len(ids)
        self.shape = shape
        self.transform = transform

    def __len__(self):
        return len(self.locations)

    def __getitem__(self, idx):
        center = self.locations[idx]
        corner = center - (np.array(self.shape) // 2)
        array = np.array(
            self.zarr_array[
                corner[0] : corner[0] + self.shape[0],
                corner[1] : corner[1] + self.shape[1],
                corner[2] : corner[2] + self.shape[2],
            ]
        )[np.newaxis]
        this_id = int(self.ids[idx])
        if self.transform:
            return self.transform(array), this_id
        return array, this_id


class Transform:
    def __init__(self, mean, std, max_value=255):
        self.mean = mean
        self.std = std
        self.max_value = max_value

    def __call__(self, sample):
        return torch.from_numpy(
            ((sample / self.max_value) - self.mean) / self.std
        ).float()


def save_output(results, identifiers, class_names_ordered, output_file):
    to_out = pd.DataFrame(np.vstack(results), columns=class_names_ordered)
    to_out["id"] = np.hstack(identifiers)
    to_out.to_feather(output_file)


@torch.no_grad()
def validate(
    model,
    val_gt_location,
    container,
    dataset,
    num_transmitters: int = 6,
    experiment_dir: str = None,
    checkpoint_number=100000,
    nt_name="nt_name",
    point_id="point_id",
    num_workers=12,
    input_shape=(80, 80, 80),
    batch_size=32,
    num_output_splits=10,
    num_partitions: int = 1,
    partition_id: int = 1,
    output_dir: str = None,
):
    """
    Run prediction on validation data.

    Parameters
    ----------
    model : torch.nn.Module
        Model to validate.
    val_gt_location : str
        Location of the validation ground truth. Expected to be a feather file.
    container : str
        Zarr container location.
    dataset : str
        Name of the dataset in the zarr container.
    num_transmitters : int
        Number of transmitters.
    experiment_dir : str
        Directory containing the experiment.
        Checkpoints are expected to be there, under "checkpoints".
        Evaluation results will be saved here, under "eval", unless output_dir is specified.
    nt_name : str
        Name of the column containing the transmitter names.
    point_id : str
        Name of the column containing the point ids.
    num_workers : int
        Number of workers to use for the dataloader.
    input_shape : tuple
        Shape of the input to the model.
    batch_size : int
        Batch size for validation.
    num_output_splits : int
        Number of splits to save the output in.
        This ensures that the output does not take up too much memory.
    num_partitions : int
        Number of partitions to split the validation data into for distributed inference.
    partition_id : int
        ID of the partition to validate (1-indexed).
    output_dir : str
        Directory to store the evaluation results in.
    """
    # Metadata
    experiment_dir = Path(experiment_dir)
    checkpoint_dir = experiment_dir / "checkpoints"
    checkpoint = f"{checkpoint_dir}/model_checkpoint_{checkpoint_number}"
    assert Path(checkpoint).exists(), f"Checkpoint {checkpoint} does not exist"
    # location to store output
    if output_dir is None:
        eval_dir = experiment_dir / "eval"
    else:
        eval_dir = Path(output_dir)
    eval_dir.mkdir(exist_ok=True, parents=True)

    # Load the validation ground truth
    logging.info("Reading data...")
    df = pd.read_feather(val_gt_location)
    # TODO take into account the voxel size?
    # Get coordinate locations
    locations = df[["z", "y", "x"]].values
    point_ids = df[point_id].values
    # Get the class names ordered
    if nt_name is not None:
        class_names_ordered = sorted(df[nt_name].unique())
        assert len(class_names_ordered) == num_transmitters
    else:
        class_names_ordered = [
            "acetylcholine",
            "dopamine",
            "gaba",
            "glutamate",
            "histamine",
            "octopamine",
            "serotonin",
        ]

    # Split the validation data into partitions
    partition_suffix = ""
    if num_partitions > 1:
        assert partition_id <= num_partitions
        num_samples = len(locations)
        samples_per_partition = np.ceil(num_samples / num_partitions).astype(int)
        start_idx = (partition_id - 1) * samples_per_partition
        end_idx = start_idx + samples_per_partition
        end_idx = min(end_idx, num_samples)
        locations = locations[start_idx:end_idx, :]
        point_ids = point_ids[start_idx:end_idx]

        partition_padding = len(str(num_partitions))
        partition_suffix = f"_{partition_id:0{partition_padding}d}"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Load checkpoint
    model.load_state_dict(torch.load(checkpoint)["model_state_dict"])
    # Move to device, and use DataParallel if available
    num_gpus = torch.cuda.device_count()
    logging.info(f"There are {num_gpus} GPUs available")
    model.to(device)
    model = nn.DataParallel(model, device_ids=list(range(num_gpus)))
    # Set to eval mode
    model.eval()

    z = zarr.open(container, mode="r")[dataset]
    assert isinstance(z, zarr.core.Array)
    # Get datatype
    datatype = z.dtype
    max_value = np.iinfo(datatype).max
    transform = Transform(mean=0.5, std=0.5, max_value=max_value)

    zarr_dataset = ZarrDataset(
        z, locations, point_ids, shape=input_shape, transform=transform
    )
    dataloader = torch.utils.data.DataLoader(
        zarr_dataset,
        batch_size=batch_size,
        drop_last=False,
        shuffle=False,
        num_workers=num_workers * num_gpus,
    )

    samples_per_output = np.ceil(len(dataloader) / num_output_splits).astype(int)

    results = []
    identifiers = []
    i = 0
    with torch.inference_mode():
        for inputs, ids in tqdm(dataloader, total=len(dataloader)):
            inputs = inputs.to(device)
            outputs = model(inputs)
            outputs = torch.nn.functional.softmax(outputs, dim=1)
            ids = ids.cpu().numpy().astype(np.int64)  # Ensure full precision for IDs
            identifiers.append(ids)
            results.append(outputs.cpu().numpy())
            if len(results) >= samples_per_output:
                # Save the results
                output_suffix = f"_{i:0{len(str(num_output_splits))-1}d}"
                fn = f"predictions_{checkpoint_number}{partition_suffix}{output_suffix}.feather"
                output_file = eval_dir / fn
                save_output(results, identifiers, class_names_ordered, output_file)
                results = []
                identifiers = []
                i += 1
                logging.info(f"Intermediate results saved to {output_file}")

    # Save the last results
    if len(results) > 0:
        output_suffix = f"_{i:0{len(str(num_output_splits))-1}d}"
        fn = f"predictions_{checkpoint_number}{partition_suffix}{output_suffix}.feather"
        output_file = eval_dir / fn
        save_output(results, identifiers, class_names_ordered, output_file)
        logging.info(f"Intermediate results saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Run validation/inference")
    parser.add_argument(
        "--config",
        type=str,
        default="../config.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--num_partitions",
        type=int,
        default=1,
        help="Number of partitions for distributed inference",
    )
    parser.add_argument(
        "--partition_id", type=int, default=1, help="Current partition ID"
    )
    parser.add_argument("--output_dir", type=str, help="Output directory for results")
    parser.add_argument(
        "--full_inference",
        action="store_true",
        help="Run full brain-wide inference instead of validation",
    )
    args = parser.parse_args()

    # Load configuration
    cfg = OmegaConf.load(args.config)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    # Remove logging from gunpowder
    logging.getLogger("gunpowder").setLevel(logging.WARNING)

    # Load the model
    model = create_model(cfg.model, cfg.gt)

    # Determine validation data source
    if args.full_inference and "infer" in cfg and "full" in cfg.infer:
        validation_data = cfg.infer.full.gt_val
    else:
        validation_data = cfg.gt.val

    # run validation
    validate(
        model=model,
        val_gt_location=validation_data,
        container=cfg.data.container,
        dataset=cfg.data.dataset,
        num_transmitters=cfg.gt.num_transmitters,
        nt_name=cfg.gt.nt_name,
        point_id=cfg.gt.point_id,
        num_partitions=args.num_partitions,
        partition_id=args.partition_id,
        output_dir=args.output_dir,
        **cfg.validate,
    )


if __name__ == "__main__":
    main()
