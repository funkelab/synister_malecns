from funlib.learn.torch.models import Vgg3D
import logging
import numpy as np
import pandas as pd
import tempfile
import torch
from torchvision import transforms
from tqdm import tqdm
import zarr


val_gt_location = "/nrs/funke/adjavond/projects/malecns/ground_truth/val_gt.feather"
container = "/nrs/flyem/render/n5/Z0720_07m_CNS-dvid-coords.n5"
dataset_raw = "s0"
num_transmitters = 7
eval_dir = "/nrs/funke/adjavond/projects/malecns/eval"
input_shape = (80, 80, 80)
voxel_size = (8, 8, 8)
checkpoint_dir = "/nrs/funke/adjavond/projects/malecns/checkpoints"
checkpoint_number = 140000
batch_size = 64


class ZarrDataset(torch.utils.data.Dataset):
    def __init__(self, zarr_array, locations, shape=(64, 64, 64), transform=None):
        self.zarr_array = zarr_array
        self.locations = locations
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
        # Add channel dimension
        if self.transform:
            return self.transform(array)
        return array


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
    val_gt_location,
    container,
    dataset_raw,
    num_transmitters,
    eval_dir,
    input_shape,
    voxel_size,
    checkpoint_dir,
    num_workers=12,
):
    # Metadata
    checkpoint = f"{checkpoint_dir}/model_checkpoint_{checkpoint_number}"

    # Load the validation ground truth
    logging.info("Reading data...")
    df = pd.read_feather(val_gt_location)
    # Convert the neurotransmitter names to integers
    df["neurotransmitter"] = df["nt_name"].astype("category").cat.codes
    # Multiply z, y, x by voxel size
    # df[["z", "y", "x"]] = df[["z", "y", "x"]].mul(voxel_size)
    # Make sure that we have the right number of transmitters
    assert len(df["neurotransmitter"].unique()) == num_transmitters
    # Get coordinate locations
    locations = df[["z", "y", "x"]].values
    # Get the class names ordered
    class_names_ordered = sorted(df["nt_name"].unique())

    model = Vgg3D(
        input_size=input_shape,
        fmaps=24,
        output_classes=num_transmitters,
        downsample_factors=[(2, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2)],
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    # Load checkpoint
    model.load_state_dict(torch.load(checkpoint)["model_state_dict"])

    z = zarr.open(container, mode="r")[dataset_raw]
    assert isinstance(z, zarr.core.Array)
    # Get datatype
    datatype = z.dtype
    max_value = np.iinfo(datatype).max
    transform = Transform(mean=0.5, std=0.5, max_value=max_value)

    dataset = ZarrDataset(z, locations, shape=input_shape, transform=transform)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=num_workers,
        batch_size=batch_size,
        drop_last=False,
        shuffle=False,
    )
    with open("output.txt", "w") as f:
        # Write the header
        f.write(",".join(class_names_ordered) + "\n")
        for data in tqdm(dataloader, total=len(dataloader)):
            assert (
                data.shape[2:] == input_shape
            ), f"Expected {input_shape}, got {data.shape}"
            output = model(data.to(device))
            # Get softmax
            output = torch.nn.functional.softmax(output, dim=1)
            assert output.shape[1] == num_transmitters
            # store the results
            for element in output:
                f.write(",".join([str(x) for x in element.cpu().numpy()]) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    validate(
        val_gt_location,
        container,
        dataset_raw,
        num_transmitters,
        eval_dir,
        input_shape,
        voxel_size,
        checkpoint_dir,
    )
