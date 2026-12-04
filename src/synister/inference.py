import pandas as pd
from pathlib import Path
import logging
from tqdm import tqdm
import torch
import numpy as np


def get_epoch_metrics(
    metrics_directory: str, epoch: int = None, metric: str = "balanced_accuracy"
):
    """
    Get the best epoch based on the validation loss from the metrics file.
    """
    metrics_path = Path(metrics_directory) / "training_metrics.csv"
    # Load the metrics
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics path {metrics_path} does not exist.")
    metrics = pd.read_csv(metrics_path)
    # Set the epoch as the index
    metrics.set_index("epoch", inplace=True)
    if epoch is None:
        # Select and print the epoch with the highest metric
        # Reversing the order to get the latest epoch with the best metric in case of ties
        epoch = metrics[metric][::-1].idxmax()
        logging.info(
            f"Selected epoch {epoch} with highest {metric}: {metrics[metric].max()}"
        )
    # Return metrics and the selected epoch
    return metrics.loc[epoch].to_dict(), epoch


def run_inference(model, dataloader, output, config, locations_df=None):
    model.eval()
    all_predictions = []
    all_ids = []
    # Run inference and save the predictions
    for batch, ids in tqdm(dataloader, total=len(dataloader)):
        with torch.no_grad():
            outputs = model(batch)
            probabilities = torch.nn.functional.softmax(outputs, dim=-1)
        all_predictions.extend(probabilities.cpu().numpy())
        all_ids.extend(ids.cpu().numpy())
    # Model outputs are in alphabetical order of neurotransmitters
    classes = sorted(config.gt.neurotransmitters)
    results = pd.DataFrame(all_predictions, columns=classes)
    results["predicted_neurotransmitter"] = results[classes].idxmax(axis=1)
    results.insert(0, config.gt.point_id, all_ids)
    # Add the locations back, matched on the point id
    if locations_df is not None:
        # Use the same dtype for the ids on both sides: ids come back from the model as
        # int64, and merging those with e.g. uint64 ids goes through float64 in pandas,
        # where large ids collide and rows get duplicated/mismatched.
        point_id = config.gt.point_id
        results[point_id] = results[point_id].astype(locations_df[point_id].dtype)
        results = results.merge(
            locations_df[[point_id, "x", "y", "z"]], on=point_id, how="left"
        )
    # Save to output feather file
    results.to_feather(output)
