import pandas as pd
from sklearn.model_selection import train_test_split
import logging
from omegaconf import DictConfig
import yaml


def split_data(
    base,
    val_size: float = 0.1,
    random_state: int = 12345,
    body_id: str = "body_id",
    nt_name: str = "neurotransmitter",
    neurotransmitters: list = None,
    online_val_min_per_nt: int = None,
):
    """
    Split the ground truth data into training and validation sets, stratified by neurotransmitter type.

    Parameters
    ----------
    base : str
        Location of the ground truth data. Expected to be a feather file.
    val_size : float
        Proportion of the data to include in the validation set.
    random_state : int
        Random seed for reproducibility.
    body_id: str
        Name of the column containing the body IDs.
    nt_name: str
        Name of the column containing the neurotransmitter names.
    online_val_min_per_nt: int
        Minimum number of synapses per neurotransmitter in the online validation set.
        If the rarest neurotransmitter has fewer synapses than this, the other
        neurotransmitters still get up to this many (or all they have, if fewer).
        If None, every neurotransmitter gets as many as the rarest one.
    """
    gt = pd.read_feather(base)
    # Only keep the relevant neurotransmitters if specified
    if neurotransmitters is not None:
        gt = gt[gt[nt_name].isin(neurotransmitters)].copy()
    # Make sure that the required columns are present
    assert all([col in gt.columns for col in [body_id, nt_name]])
    # Print some basic information
    logging.info(f"Total number of synapses: {len(gt)}")
    logging.info(gt[nt_name].value_counts())
    # Get the body IDs
    body_ids = gt[[body_id, nt_name]].sort_values(body_id).drop_duplicates()

    # Splitting the body IDs into training and validation sets, stratified by neurotransmitter type
    train_body, val_body = train_test_split(
        body_ids,
        test_size=val_size,
        stratify=body_ids[nt_name],
        random_state=random_state,
    )
    # Ensure that there is no overlap between the training and validation sets
    # Only allow an overlap can only exist if the body IDs have multiple neurotransmitters
    overlap = set(train_body[body_id]) & set(val_body[body_id])
    try:
        assert overlap == set()
    except AssertionError as e:
        # Drop the overlapping body IDs from both sets
        logging.warning(f"Overlapping body IDs found: {overlap}")
        train_body = train_body[~train_body[body_id].isin(overlap)]
        val_body = val_body[~val_body[body_id].isin(overlap)]
        logging.warning(
            f"Overlapping body IDs removed. New training set size: {len(train_body)}"
        )
        logging.warning(f"New validation set size: {len(val_body)}")

    # Split the ground truth data into training and validation sets
    train_gt = gt[gt[body_id].isin(train_body[body_id])]
    val_gt = gt[gt[body_id].isin(val_body[body_id])]
    # Get an "online" validation set that has the same number of synapses for each neurotransmitter
    # using as a sampling number the neurotransmitter with the fewest synapses,
    # but no fewer than `online_val_min_per_nt` (capped at what each neurotransmitter has)
    min_count = val_gt[nt_name].value_counts().min()
    if online_val_min_per_nt is not None:
        min_count = max(min_count, online_val_min_per_nt)
    online_val_gt = (
        val_gt.groupby(nt_name)
        .apply(lambda x: x.sample(n=min(min_count, len(x)), random_state=random_state))
        .reset_index(drop=True)
    )

    # print some basic information about the split
    logging.info(f"Training set size: {len(train_gt)}")
    logging.info(train_gt[nt_name].value_counts())
    logging.info(f"Validation set size: {len(val_gt)}")
    logging.info(val_gt[nt_name].value_counts())
    logging.info(f"Online validation set size: {len(online_val_gt)}")
    logging.info(online_val_gt[nt_name].value_counts())
    return train_gt, online_val_gt, val_gt
