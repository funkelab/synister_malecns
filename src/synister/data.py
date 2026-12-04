import pandas as pd
import numpy as np
import torch
import zarr
from torch.utils.data import Dataset
from monai.transforms import (
    Compose,
    ScaleIntensity,
    RandAxisFlip,
    RandScaleIntensityFixedMean,
    RandShiftIntensity,
    RandAffine,
    RandGaussianNoise,
    RandGaussianSmooth,
)


def train_transform():
    transform = Compose(
        [
            ScaleIntensity(minv=-1, maxv=1),
            # Augmentations
            RandAxisFlip(prob=0.5),
            RandAffine(
                prob=0.5,
                rotate_range=(np.pi, np.pi, np.pi),
                shear_range=(0.1, 0.1, 0.1),
                translate_range=(10, 10, 10),
                scale_range=(0.1, 0.1, 0.1),
            ),
            RandScaleIntensityFixedMean(prob=0.5, factors=0.2),
            RandShiftIntensity(prob=0.5, offsets=0.2),
            RandGaussianNoise(prob=0.5, mean=0.0, std=0.1),
            RandGaussianSmooth(
                prob=0.5, sigma_x=(0.1, 0.5), sigma_y=(0.1, 0.5), sigma_z=(0.1, 0.5)
            ),
        ]
    )
    return transform


def test_transform():
    transform = Compose(
        [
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
        metadata_dataframe: pd.DataFrame,
        label_column="neurotransmitter",
        location_columns=["z", "y", "x"],
        id_column="point_id",
        shape=(64, 64, 64),
        transform=None,
        classes=None,
        sample_weights=None,
        class_weights=None,
    ):
        """
        Dataset to load samples from a zarr array based on locations specified in a ground truth file.

         Parameters:
         -----------
         zarr_array : str or zarr.Array
            The zarr array containing the volume data.
         metadata_dataframe : pd.DataFrame
            DataFrame containing metadata with locations and labels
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
             Full list of classes, in label-index order. Labels are mapped to their
             position in this list, even if some classes are absent from the data.
             If None, uses all classes found in data
        sample_weights: optional str, bool
            If it is a string, it should be the name of a column in the metadata dataframe
            containing sample weights for each location. If True, compute sample weights
            based on class frequencies. If None or False, no sample weights are used -- all samples are sampled equally.
        """
        # Handle zarr array input
        self.zarr_array = zarr_array
        self.shape = shape
        self.transform = transform
        self.locations = metadata_dataframe[location_columns].values
        self.labels = None
        self.ids = None
        if id_column is not None:
            try:
                self.ids = metadata_dataframe[id_column].values
            except KeyError:
                raise KeyError(
                    f"ID column '{id_column}' not found in metadata DataFrame."
                )
        if label_column is not None:
            try:
                label_values = metadata_dataframe[label_column]
            except KeyError:
                raise KeyError(
                    f"Label column '{label_column}' not found in metadata DataFrame."
                )
            if classes is not None:
                # Map labels against the full class list, so indices stay fixed
                # even when some classes are missing from this data
                self.labels = pd.Categorical(label_values, categories=classes).codes
                unknown = set(label_values[self.labels == -1])
                if unknown:
                    raise ValueError(f"Labels {unknown} not found in classes {classes}.")
            else:
                self.labels = label_values.astype("category").cat.codes.values

        self.has_labels = self.labels is not None

        if self.has_labels:
            # Create class mapping from unique labels
            unique_labels = np.unique(self.labels)
            if classes is not None:
                self.class_names = {i: name for i, name in enumerate(classes)}
            else:
                self.class_names = {
                    i: str(label) for i, label in enumerate(unique_labels)
                }
            # if the class weights are already a list or tensor, use them directly
            if isinstance(class_weights, (list, torch.Tensor)):
                self.weights = torch.tensor(class_weights, dtype=torch.float32)
            elif class_weights is True:
                # Compute class weights from data
                self.weights = compute_class_weights(self.labels, len(self.class_names))
            else:
                # Return all ones
                self.weights = torch.ones(len(self.class_names), dtype=torch.float32)
        else:
            self.class_names = None
            self.weights = None

        # Create sample weights if requested
        # This affects how the samples are selected during training
        if isinstance(sample_weights, str):
            if sample_weights not in metadata_dataframe.columns:
                raise ValueError(
                    f"Column '{sample_weights}' not found in metadata DataFrame."
                )
            self.sample_weights = metadata_dataframe[sample_weights].values
        elif sample_weights is True and self.has_labels:
            # Compute sample weights based on class weights
            self.sample_weights = torch.tensor(
                [self.weights[label] for label in self.labels], dtype=torch.float32
            )
        elif sample_weights is True and not self.has_labels:
            raise ValueError(
                "Cannot compute sample weights based on class frequencies without labels."
            )
        else:
            # Sample weights for each location, if provided, else set to ones
            self.sample_weights = torch.ones(len(self.locations), dtype=torch.float32)

        assert len(self.locations) == len(self.ids)
        if self.has_labels:
            assert len(self.locations) == len(self.labels)

    def __len__(self):
        return len(self.locations)

    def crop_bounds(self, locations):
        """
        Start and stop (exclusive) corners of the crops centered on `locations`.
        These can lie outside of the volume for locations close to its border.
        """
        start = np.asarray(locations).astype(np.int64) - np.array(self.shape) // 2
        return start, start + np.array(self.shape)

    def num_out_of_bounds(self):
        """Number of locations whose crop extends past the volume and needs padding."""
        start, stop = self.crop_bounds(self.locations)
        volume_shape = np.array(self.zarr_array.shape[-len(self.shape) :])
        return int(((start < 0) | (stop > volume_shape)).any(axis=1).sum())

    def read_crop(self, center):
        """
        Read the crop of size `self.shape` centered on `center`.

        If the crop extends past the volume, the part inside of the volume is read and
        padded to the full size by reflection, which keeps the intensity range of the
        crop. A crop entirely outside of the volume is all zeros.
        """
        start, stop = self.crop_bounds(center)
        volume_shape = np.array(self.zarr_array.shape[-len(self.shape) :])
        valid_start = np.clip(start, 0, volume_shape)
        valid_stop = np.clip(stop, 0, volume_shape)
        if np.any(valid_stop <= valid_start):
            return np.zeros(self.shape, dtype=self.zarr_array.dtype)
        array = np.array(
            self.zarr_array[
                tuple(slice(int(a), int(b)) for a, b in zip(valid_start, valid_stop))
            ]
        )
        pad_width = list(zip(valid_start - start, stop - valid_stop))
        if np.any(pad_width):
            if min(array.shape) > 1:
                array = np.pad(array, pad_width, mode="reflect")
            else:
                # Reflection needs at least two voxels along each axis
                array = np.pad(array, pad_width, mode="edge")
        return array

    def __getitem__(self, idx):
        if idx >= len(self.locations):
            raise IndexError("Index out of bounds for dataset.")

        array = self.read_crop(self.locations[idx])[
            np.newaxis, ...
        ]  # add channel axis as first dimension

        this_id = int(self.ids[idx])

        if self.transform:
            array = self.transform(array)

        if self.has_labels:
            return array, self.labels[idx]
        else:
            return array, this_id
