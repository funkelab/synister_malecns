"""
Run validation on a model checkpoint.
"""

import gunpowder as gp
from funlib.learn.torch.models import Vgg3D
import logging
import pandas as pd
import torch
from pathlib import Path
import numpy as np
from tqdm import tqdm


val_gt_location = "/nrs/funke/adjavond/projects/malecns/ground_truth/val_gt.feather"
container = "/nrs/flyem/render/n5/Z0720_07m_CNS-dvid-coords.n5"
dataset_raw = "s0"
num_transmitters = 7
eval_dir = "/nrs/funke/adjavond/projects/malecns/eval"
input_shape = (80, 80, 80)
voxel_size = (10, 10, 10)
checkpoint_dir = "/nrs/funke/adjavond/projects/malecns/checkpoints"
checkpoint_number = 140000
batch_size = 1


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
):
    # Metadata
    input_shape = gp.Coordinate(input_shape)
    voxel_size = gp.Coordinate(voxel_size)
    input_size = input_shape * voxel_size
    checkpoint = f"{checkpoint_dir}/model_checkpoint_{checkpoint_number}"

    # Load the validation ground truth
    logging.info("Reading data...")
    df = pd.read_feather(val_gt_location)
    # Convert the neurotransmitter names to integers
    df["neurotransmitter"] = df["nt_name"].astype("category").cat.codes
    # Multiply z, y, x by voxel size
    df[["z", "y", "x"]] = df[["z", "y", "x"]].mul(voxel_size)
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

    logging.info("Preparing pipeline")
    raw = gp.ArrayKey("RAW")
    prediction = gp.ArrayKey("PREDICTION")

    pipeline = gp.ZarrSource(
        container,
        datasets={raw: dataset_raw},
        array_specs={raw: gp.ArraySpec(interpolatable=True, voxel_size=voxel_size)},
    )

    pipeline += gp.SpecifiedLocation(locations, choose_randomly=False)
    pipeline += gp.Normalize(raw)
    pipeline += gp.IntensityScaleShift(raw, 2, -1)
    pipeline += gp.Stack(batch_size)
    pipeline += gp.Unsqueeze([raw], axis=1)

    pipeline += gp.torch.Predict(
        model,
        inputs={0: raw},
        outputs={0: prediction},
        array_specs={prediction: gp.ArraySpec(nonspatial=True)},
        device=device,
        checkpoint=checkpoint,
    )

    request = gp.BatchRequest()
    request.add(raw, input_size)
    request[prediction] = gp.ArraySpec(nonspatial=True)

    predictions = []
    logging.info("Starting prediction...")
    with gp.build(pipeline):
        for i in tqdm(range(0, len(locations) + batch_size, batch_size)):
            batch = pipeline.request_batch(request)
            predictions.append(batch[prediction].data)

    # Add the predictions to the dataframe
    predictions = np.concatenate(predictions)[
        : len(locations)
    ]  # num_transmitters x num_samples
    for i, nt_name in enumerate(class_names_ordered):
        df[f"p_{nt_name}"] = predictions[i]

    # Save the dataframe to the eval directory
    eval_dir = Path(eval_dir)
    eval_dir.mkdir(exist_ok=True, parents=True)
    df.to_feather(eval_dir / f"val_predictions_{checkpoint_number}.feather")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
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
