import pandas as pd
import numpy as np
import torch
import zarr
from torch.utils.data import Dataset
from monai.transforms import (
    Compose,
    EnsureChannelFirst,
    ScaleIntensity,
    RandRotate90,
    RandAxisFlip,
    RandScaleIntensityFixedMean,
    RandShiftIntensity,
)


def train_transform():
    transform = Compose(
        [
            EnsureChannelFirst(channel_dim=-1),
            ScaleIntensity(minv=-1, maxv=1),
            # Augmentations
            RandAxisFlip(prob=0.5),
            RandRotate90(prob=0.5, spatial_axes=(0, 1)),
            RandScaleIntensityFixedMean(prob=0.5, factors=0.2),
            RandShiftIntensity(prob=0.5, offsets=0.2),
        ]
    )
    return transform


def test_transform():
    transform = Compose(
        [
            EnsureChannelFirst(channel_dim=-1),
            ScaleIntensity(minv=-1, maxv=1),
        ]
    )
    return transform


def compute_class_weights(classes, num_classes):
    """
    Compute class weights based on the frequency of each class.
    """
    class_counts = np.bincount(classes, minlength=num_classes)
    # Handle classes that don't appear in this split
    class_counts = np.where(class_counts == 0, 1, class_counts)
    total_count = class_counts.sum()
    class_weights = total_count / (num_classes * class_counts)
    class_weights = torch.tensor(class_weights, dtype=torch.float32)
    assert (
        len(class_weights) == num_classes
    ), f"Class weights length {len(class_weights)} does not match number of classes {num_classes}"
    return class_weights


class ZarrDataset(Dataset):
    def __init__(
        self,
        zarr_array,
        metadata_path=None,
        locations=None,
        ids=None,
        labels=None,
        label_column="neurotransmitter",
        location_columns=["z", "y", "x"],
        id_column="point_id",
        shape=(64, 64, 64),
        transform=None,
        classes=None,
    ):
        """
        Dataset to load samples from a zarr array based on locations specified in a ground truth file.

         Parameters:
         -----------
         zarr_array : str or zarr.Array
                The zarr array containing the volume data.
         metadata_path : str, optional
             Path to feather file containing ground truth data
         locations : array-like, optional
             Direct array of locations (z, y, x). Used if metadata_path is None
         ids : array-like, optional
             Direct array of IDs. Used if metadata_path is None
         labels : array-like, optional
             Direct array of labels. Used if metadata_path is None
         label_column : str
             Column name in metadata to use for labels (default: "neurotransmitter")
         location_columns : list
             Column names for location coordinates (default: ["z", "y", "x"])
         id_column : str
             Column name for unique identifiers (default: "point_id")
         shape : tuple
             Shape of crop around each location (default: (64, 64, 64))
         transform : callable, optional
             Transform to apply to each sample
         classes : list, optional
             Specific classes to use. If None, uses all classes found in data
        """
        # Handle zarr array input
        self.zarr_array = zarr_array
        self.shape = shape
        self.transform = transform
        self.label_column = label_column
        self.location_columns = location_columns
        self.id_column = id_column

        if metadata_path is not None:
            # Load from ground truth metadata
            self.locations, self.ids, self.labels, self.class_names = (
                self._read_metadata(
                    metadata_path, classes, label_column, location_columns, id_column
                )
            )
            self.weights = compute_class_weights(self.labels, len(self.class_names))
            self.has_labels = True
        else:
            # Use provided arrays directly
            if locations is None or ids is None:
                raise ValueError(
                    "Must provide either metadata_path or both locations and ids"
                )

            self.locations = np.array(locations)
            self.ids = np.array(ids)
            self.labels = np.array(labels) if labels is not None else None
            self.has_labels = labels is not None

            if self.has_labels:
                # Create class mapping from unique labels
                unique_labels = np.unique(self.labels)
                if classes is not None:
                    self.class_names = {i: name for i, name in enumerate(classes)}
                else:
                    self.class_names = {
                        i: str(label) for i, label in enumerate(unique_labels)
                    }
                self.weights = compute_class_weights(self.labels, len(self.class_names))
            else:
                self.class_names = None
                self.weights = None

        assert len(self.locations) == len(self.ids)
        if self.has_labels:
            assert len(self.locations) == len(self.labels)

    def _read_metadata(
        self, metadata_path, classes, label_column, location_columns, id_column
    ):
        """
        Reads metadata from a Feather file and extracts locations, IDs, and labels.
        """
        metadata = pd.read_feather(metadata_path)

        # Extract locations
        locations = metadata[location_columns].values
        # Extract IDs
        ids = metadata[id_column].values
        # Handle labels
        if label_column in metadata.columns:
            # Get all available class names from the metadata column
            available_classes = metadata[label_column].astype("category").cat.categories
            if classes is None:
                classes = available_classes

            # Create class name mapping
            class_names = {i: name for i, name in enumerate(classes)}
            # Convert labels to numerical values
            labels = metadata[label_column].astype("category").cat.codes.values
        else:
            # No labels available
            labels = None
            class_names = None

        return locations, ids, labels, class_names

    def __len__(self):
        return len(self.locations)

    def __getitem__(self, idx):
        if idx >= len(self.locations):
            raise IndexError("Index out of bounds for dataset.")

        center = self.locations[idx]
        corner = center - (np.array(self.shape) // 2)

        # Extract crop from zarr array
        array = np.array(
            self.zarr_array[
                corner[0] : corner[0] + self.shape[0],
                corner[1] : corner[1] + self.shape[1],
                corner[2] : corner[2] + self.shape[2],
            ]
        )[
            np.newaxis
        ]  # Add channel dimension

        this_id = int(self.ids[idx])

        if self.transform:
            array = self.transform(array)

        if self.has_labels:
            return array, self.labels[idx]
        else:
            return array, this_id
