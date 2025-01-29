import logging
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm
import zarr
import hydra
import hydra.utils as hu
from omegaconf import DictConfig
from torch import nn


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
        Evaluation results will be saved here, under "eval".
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
    """
    # Metadata
    experiment_dir = Path(experiment_dir)
    checkpoint_dir = experiment_dir / "checkpoints"
    checkpoint = f"{checkpoint_dir}/model_checkpoint_{checkpoint_number}"
    assert Path(checkpoint).exists(), f"Checkpoint {checkpoint} does not exist"
    # location to store output
    eval_dir = experiment_dir / "eval"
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

    samples_per_output = len(dataloader) // num_output_splits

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
                output_file = eval_dir / f"predictions_{checkpoint_number}_{i}.feather"
                to_out = pd.DataFrame(np.vstack(results), columns=class_names_ordered)
                to_out["id"] = np.hstack(identifiers)
                to_out.to_feather(output_file)
                results = []
                identifiers = []
                i += 1
                logging.info(f"Intermediate results saved to {output_file}")


@hydra.main(config_path="../config", config_name="validate")
def main(cfg: DictConfig):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    # Remove logging from gunpowder
    logging.getLogger("gunpowder").setLevel(logging.WARNING)

    # Load the model
    model = hu.instantiate(cfg.model, _convert_="partial")
    # training data
    validation_data = cfg.gt.val

    # run validation
    validate(
        model=model,
        # Get the data location
        val_gt_location=validation_data,
        **cfg.validate,
    )


if __name__ == "__main__":
    main()
