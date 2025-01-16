# A script to debug using pixi, hydra, and other tools on the remote machine
import torch
import torch.distributed as dist
import os
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler
import time
import logging
from pathlib import Path
import pandas as pd
import numpy as np
import hydra
import hydra.utils as hu
from omegaconf import DictConfig
import zarr
import os
from datetime import timedelta

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["HYDRA_FULL_ERROR"] = "1"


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


def setup_logger(rank, log_dir="logs", to_console=True):
    logger = logging.getLogger(f"rank_{rank}")
    logger.setLevel(logging.INFO)
    # Formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    if log_dir:  # Set up the file handler
        log_dir = Path(log_dir)
        log_dir.mkdir(exist_ok=True)
        log_file = log_dir / f"rank_{rank}.log"

        # File handler
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    if to_console:  # Set up the console handler
        # console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger


def setup_output_file(rank, output_dir="output"):
    """
    Setup location to store the results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / f"rank_{rank}.feather"
    return output_file


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"

    # initialize the process group
    dist.init_process_group("gloo", rank=rank, world_size=world_size)


def cleanup():
    dist.destroy_process_group()


def load_data(
    val_gt_location,
    container,
    dataset,
    point_id="point_id",
    nt_name="nt_name",
    num_transmitters=7,
    input_shape=(80, 80, 80),
):
    # Load the validation ground truth
    logging.info("Reading data...")
    df = pd.read_feather(val_gt_location)
    # TODO take into account the voxel size?
    # Get coordinate locations
    locations = df[["z", "y", "x"]].values
    point_ids = df[point_id].values
    # Get the class names ordered
    class_names_ordered = sorted(df[nt_name].unique())
    assert len(class_names_ordered) == num_transmitters
    z = zarr.open(container, mode="r")[dataset]
    assert isinstance(z, zarr.core.Array)
    # Get datatype
    datatype = z.dtype
    max_value = np.iinfo(datatype).max
    transform = Transform(mean=0.5, std=0.5, max_value=max_value)

    zarr_dataset = ZarrDataset(
        z, locations, point_ids, shape=input_shape, transform=transform
    )
    return zarr_dataset, class_names_ordered


def demo_basic(
    rank,
    world_size,
    model_config,
    container,
    dataset,
    val_gt_location,
    num_transmitters,
    experiment_dir,
    checkpoint_number,
    batch_size=8,
    num_workers=12,
    log_every=100,
    log_to_console=True,
):
    """
    Process data on one GPU.

    Parameters
    ----------
    rank : int
        Rank of the current process.
    world_size : int
        Number of processes.
    model_config: dict
        The configuration object for the model.
    container : str
        Zarr container location.
    dataset : str
        Name of the dataset in the zarr container.
    val_gt_location : str
        Location of the validation ground truth. Expected to be a feather file.
    num_transmitters : int
        Number of transmitters.
    experiment_dir : str
        Directory containing the experiment. The checkpoints are expected to be there under "checkpoints"
    checkpoint_number : int
        Number of the checkpoint to use.
    batch_size : int
        Batch size, defaults to 8.
    num_workers : int
        Number of workers for the dataloader, defaults to 12.
    log_every : int
        Log every `log_every` batches, defaults to 10.
    log_dir : str
        Directory to store logs, defaults to "logs".
    output_dir : str
        Directory to store outputs, defaults to "output".
    log_to_console : bool
        Log to console, defaults to True.
    """
    experiment_dir = Path(experiment_dir)
    checkpoint_dir = experiment_dir / "checkpoints"
    checkpoint = f"{checkpoint_dir}/model_checkpoint_{checkpoint_number}"
    assert Path(checkpoint).exists(), f"Checkpoint {checkpoint} does not exist"
    # location to store evaluation outputs
    eval_dir = experiment_dir / "eval"
    eval_dir.mkdir(exist_ok=True, parents=True)
    log_dir = eval_dir / "logs"

    logger = setup_logger(rank, log_dir=log_dir, to_console=log_to_console)
    logger.info(f"Running on rank {rank} / {world_size}")

    setup(rank, world_size)
    # create model and move it to GPU with id rank
    device = torch.device("cuda", rank)
    model = hu.instantiate(model_config, _convert_="partial").to(device)
    map_location = {"cuda:%d" % 0: "cuda:%d" % rank}
    ddp_model = DDP(model, device_ids=[rank])
    ddp_model.module.load_state_dict(
        torch.load(checkpoint, map_location=map_location, weights_only=True)[
            "model_state_dict"
        ]
    )
    ddp_model.eval()

    zarr_dataset, class_names_ordered = load_data(
        val_gt_location,
        container,
        dataset,
        point_id="point_id",
        nt_name="nt_name",
        num_transmitters=num_transmitters,
        input_shape=(80, 80, 80),
    )
    num_samples = len(zarr_dataset)
    sampler = DistributedSampler(
        zarr_dataset, num_replicas=world_size, rank=rank, shuffle=False
    )
    val_loader = DataLoader(
        zarr_dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers
    )

    t0 = time.perf_counter()
    t1 = t0
    i = 0
    samples = 0
    all_outputs = []
    with torch.no_grad():
        for val_data in val_loader:
            inputs, labels = val_data
            inputs = inputs.to(rank)
            outputs = torch.softmax(ddp_model(inputs), dim=1)
            i += 1
            samples += len(outputs)
            if i % log_every == 0:
                t2 = time.perf_counter()
                expected_time = (num_samples // world_size) * ((t2 - t1) / samples)
                logger.info(
                    f"Rank {rank} processed {samples} samples in {t2-t1:.2f} seconds; Expected time for all samples: {timedelta(seconds=expected_time)}."
                )
                samples = 0
                t1 = t2
            # Add labels and outputs to the list
            all_outputs.append(
                np.concatenate(
                    [labels.cpu().numpy()[:, np.newaxis], outputs.cpu().numpy()], axis=1
                )
            )

    # Save the results
    output_file = setup_output_file(rank, output_dir=eval_dir)
    logger.info(f"Saving results to {output_file}")
    pd.DataFrame(
        np.concatenate(all_outputs), columns=["id", *class_names_ordered]
    ).to_feather(output_file)

    cleanup()
    logger.info(
        f"Finished running {samples} samples on rank {rank} in {time.perf_counter() - t0:.2f} seconds."
    )


@hydra.main(config_path="../config", config_name="validate", version_base="1.1")
def main(cfg: DictConfig, merge_outputs=True, delete_partial_outputs=True):
    world_size = torch.cuda.device_count()
    base_dir = Path("/nrs/funke/adjavond/projects/malecns/2025-01-13/15-30-39/")
    eval_dir = base_dir / "eval"
    eval_dir.mkdir(exist_ok=True, parents=True)

    # arguments
    experiment_dir = str(base_dir)
    checkpoint_number = 160000
    batch_size = 32
    num_workers = 12
    log_every = 100
    log_to_console = False

    container = cfg.data.container
    dataset = cfg.data.dataset
    val_gt_location = cfg.gt.val
    num_transmitters = cfg.gt.num_transmitters

    mp.spawn(
        demo_basic,
        args=(
            world_size,
            cfg.model,
            container,
            dataset,
            val_gt_location,
            num_transmitters,
            experiment_dir,
            checkpoint_number,
            batch_size,
            num_workers,
            log_every,
            log_to_console,
        ),
        nprocs=world_size,
        join=True,
    )

    if merge_outputs:
        # merge outputs
        output_files = list(eval_dir.glob("*.feather"))
        all_outputs = []
        for output_file in output_files:
            all_outputs.append(pd.read_feather(output_file))
        all_outputs = pd.concat(all_outputs)
        all_outputs.to_feather(eval_dir / f"all_outputs_{checkpoint_number}.feather")
        logging.info(
            f"Results merged and saved to {str(eval_dir)}/all_outputs_{checkpoint_number}.feather"
        )
        if delete_partial_outputs:
            for output_file in output_files:
                output_file.unlink()
            logging.info("Partial outputs deleted.")


if __name__ == "__main__":
    main()
