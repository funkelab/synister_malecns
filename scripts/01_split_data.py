import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from pathlib import Path
import logging


def split_data(
    gt_location: str = "/groups/flyem/data/scratchspace/flyemflows/cns-full/neurotransmitters/malecns-tbars-neurotransmitter-groundtruth-2024-12-17.feather",
    val_size: float = 0.8,
    random_state: int = 42,
    save_to: str = None,
):
    """
    Split the ground truth data into training and validation sets, stratified by neurotransmitter type.

    Parameters
    ----------
    gt_location : str
        Location of the ground truth data. Expected to be a feather file.
    val_size : float
        Proportion of the data to include in the validation set.
    random_state : int
        Random seed for reproducibility.
    save_to : str
        Directory to save the training and validation sets. If None, the data is not saved.
        The data are saved as feather files.
    """

    gt = pd.read_feather(gt_location)
    # Print some basic information
    logging.info(f"Total number of synapses: {len(gt)}")
    logging.info(gt.nt_name.value_counts())
    # Get the body IDs
    body_ids = gt[["body", "nt_name"]].sort_values("body").drop_duplicates()
    # Check if any body id has more than one neurotransmitter
    assert body_ids.body.value_counts().max() == 1

    # Splitting the body IDs into training and validation sets, stratified by neurotransmitter type
    train_body, val_body = train_test_split(
        body_ids,
        test_size=val_size,
        stratify=body_ids.nt_name,
        random_state=random_state,
    )
    # Ensure that there is no overlap between the training and validation sets
    assert len(set(train_body.body) & set(val_body.body)) == 0
    # Split the ground truth data into training and validation sets
    train_gt = gt[gt.body.isin(train_body.body)]
    val_gt = gt[gt.body.isin(val_body.body)]
    # Ensure that there is no overlap between the training and validation sets
    assert len(set(train_gt.point_id) & set(val_gt.point_id)) == 0
    # Save
    if save_to is not None:
        logging.info(f"Saving the training and validation sets to {save_to}")
        save_dir = Path(save_to)
        save_dir.mkdir(parents=True, exist_ok=True)
        train_gt.to_feather(save_dir / "train_gt.feather")
        val_gt.to_feather(save_dir / "val_gt.feather")
    return train_gt, val_gt


if __name__ == "__main__":
    save_to = "/nrs/funke/adjavond/projects/malecns/ground_truth/"
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    # Split the data
    train_gt, val_gt = split_data(save_to=save_to)
    # Get counts for training set
    print("Training set")
    print(train_gt.nt_name.value_counts())
    print("Training set, normalized")
    print(train_gt.nt_name.value_counts() / len(train_gt))
    # Get counts for validation set
    print("Validation set")
    print(val_gt.nt_name.value_counts())
    print("Validation set, normalized")
    print(val_gt.nt_name.value_counts() / len(val_gt))
