import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


if __name__ == "__main__":
    # Ground truth

    val_gt_location = "/nrs/funke/adjavond/projects/malecns/ground_truth/val_gt.feather"
    val_gt = pd.read_feather(val_gt_location)
    gt = val_gt["nt_name"].astype("category").cat.codes

    # Predictions
    val_pred = pd.read_feather(
        "/nrs/funke/adjavond/projects/malecns/2025-01-13/15-30-39/eval/all_outputs_160000.feather"
    )
    print(val_pred.head())
    print(len(gt))
    print(len(val_pred))
    print(val_gt.head())
    import sys

    sys.exit()
    num_predictions = len(val_pred)
    print("Number of predictions:", num_predictions)
    print("Number of ground truth labels:", len(gt))
    print("Fraction done:", num_predictions / len(gt))

    # Accuracy
    accuracy = (gt.values[:num_predictions] == val_pred.values.argmax(axis=1)).mean()
    print(f"Accuracy: {accuracy:.4f}")

    optic_lobe_only = True
    if optic_lobe_only:
        name = "confusion_matrix_optic_lobe.png"
        is_optic_lobe = val_gt["major"].str.contains("Optic").values[:num_predictions]
        optic_lobe_gt = gt[:num_predictions][is_optic_lobe]
        assert all(
            val_gt[:num_predictions][is_optic_lobe]["major"].str.contains("Optic")
        )
        optic_lobe_pred = val_pred.iloc[is_optic_lobe]
        confusion_matrix = pd.crosstab(
            optic_lobe_gt,
            optic_lobe_pred.values.argmax(axis=1),
            rownames=["Actual"],
            colnames=["Predicted"],
            normalize="index",
        )
    else:
        name = "confusion_matrix.png"
        confusion_matrix = pd.crosstab(
            gt.values[:num_predictions],
            val_pred.values.argmax(axis=1),
            rownames=["Actual"],
            colnames=["Predicted"],
            normalize="index",
        )
    confusion_matrix.columns = sorted(val_gt["nt_name"].unique())
    confusion_matrix.index = sorted(val_gt["nt_name"].unique())
    # Plot confusion matrix as a heatmap,
    plt.imshow(confusion_matrix, interpolation="none", cmap="Blues", vmin=0, vmax=1)
    # Add annotations to the heatmap
    for (i, j), val in np.ndenumerate(confusion_matrix.values):
        color = "black" if val < 0.5 else "white"
        plt.text(j, i, f"{val:.2f}", ha="center", va="center", color=color)
    # Add labels for the axes
    plt.xticks(
        range(len(confusion_matrix.columns)), confusion_matrix.columns, rotation=90
    )
    plt.yticks(range(len(confusion_matrix.index)), confusion_matrix.index)
    # TODO add the "Total" column as labels on along the "Actual" axis
    # Add total number of instances per class as a column
    # Save the plot as a PNG file
    plt.savefig(name, bbox_inches="tight")
