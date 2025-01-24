import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from natsort import natsorted
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt


def make_confusion_matrix(val_pred, name, title):
    from_to = val_pred[["gt_nt", "predicted_nt"]].stack().unique()
    # Confusion matrix
    confusion_matrix = pd.crosstab(
        val_pred["gt_nt"],
        val_pred["predicted_nt"],
        rownames=["Actual"],
        colnames=["Predicted"],
        normalize="index",
    ).reindex(index=from_to, columns=from_to)

    # Re-sort the confusion matrix to match the order of the ground truth
    confusion_matrix = confusion_matrix.reindex(
        index=sorted(val_pred["gt_nt"].unique()),
        columns=sorted(val_pred["predicted_nt"].unique()),
    )
    # Plot confusion matrix as a heatmap,
    plt.figure(figsize=(7, 7))
    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt=".1%",
        cmap=sns.cubehelix_palette(20, start=2, rot=0, dark=0, light=1, reverse=True),
        vmin=0,
        vmax=1,
        linewidths=0.5,
        cbar=False,
    )
    plt.title(title)
    # Save the plot as a PNG file
    plt.savefig(name, bbox_inches="tight")


def main(
    val_gt_location: str,
    prediction_location: str,
    prediction_checkpoint: str,
    optic_lobe_only: bool = False,
):
    # Ground truth
    val_gt = pd.read_feather(val_gt_location)

    # Predictions
    prediction_location = Path(prediction_location)
    # Prediction is split up into multiple files, find all files with the same prefix and natsort them
    val_pred = pd.concat(
        pd.read_feather(f)
        for f in natsorted(
            prediction_location.glob(f"{prediction_checkpoint}_*.feather")
        )
    )

    num_predictions = len(val_pred)
    print("Number of predictions:", num_predictions)
    print("Number of ground truth labels:", len(val_gt))
    print("Fraction done:", num_predictions / len(val_gt))

    # FIXME: why are there some missing?
    # Set the "id" column as the index for val_pred, rename it to "point_id"
    val_pred.set_index("id", inplace=True)
    val_pred.index.name = "point_id"
    # set the "point_id" column as the index for val_gt
    val_gt.set_index("point_id", inplace=True)

    val_pred["predicted_nt"] = val_pred.idxmax(axis=1)
    val_pred["gt_nt"] = val_gt["nt_name"]  # Match on the index
    val_pred["body"] = val_gt["body"]  # Match on the index

    # Accuracy
    accuracy = (val_pred["predicted_nt"] == val_pred["gt_nt"]).mean()
    print(f"Accuracy per synapse: {accuracy:.4f}")

    # Get body predicitions with majority vote
    body_predictions = val_pred.groupby("body")["predicted_nt"].value_counts()
    with_unknowns = []
    for body, counts in body_predictions.groupby(level=0):
        if len(counts) == 1:
            with_unknowns.append(counts.index[0][1])
            continue
        # Get the two most frequent names
        (best_name, best_count), (_, second_best_count) = counts.nlargest(2).items()
        # If the difference between the two most frequent names is more than 10%, use the best name, otherwise use "unknown"
        if ((best_count - second_best_count) / best_count) > 0.1:
            with_unknowns.append(best_name[1])
        else:
            with_unknowns.append("unknown")
    body_predictions = pd.Series(with_unknowns, index=body_predictions.index.levels[0])

    # Get body ground truth
    body_predictions = body_predictions.to_frame(name="predicted_nt")
    body_predictions["gt_nt"] = val_gt.groupby("body")["nt_name"].first()
    # Accuracy
    accuracy = (body_predictions["predicted_nt"] == body_predictions["gt_nt"]).mean()
    print(f"Accuracy per body: {accuracy:.4f}")

    # making the confusion matrix
    make_confusion_matrix(
        val_pred, "notebooks/confusion_matrix_2.png", "All brain regions"
    )

    # confusion matrix for the optic lobe
    is_optic_lobe = val_gt["major"].str.contains("Optic")
    optic_lobe = val_pred.loc[is_optic_lobe]
    make_confusion_matrix(
        optic_lobe, "notebooks/confusion_matrix_optic_lobe_2.png", "Optic lobe only"
    )

    # confusion matrix for the body
    make_confusion_matrix(
        body_predictions, "notebooks/confusion_matrix_body_2.png", "Body"
    )
    return


if __name__ == "__main__":
    val_gt_location = "/nrs/funke/adjavond/projects/malecns/ground_truth/val_gt.feather"
    prediction_location = (
        "/nrs/funke/adjavond/projects/malecns/2025-01-13/15-30-39/eval/"
    )
    prediction_checkpoint = "predictions_160000"
    optic_lobe_only = False

    main(
        val_gt_location,
        prediction_location,
        prediction_checkpoint,
        optic_lobe_only=optic_lobe_only,
    )
