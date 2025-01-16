import pandas as pd

if __name__ == "__main__":
    # Ground truth
    train_gt_location = (
        "/nrs/funke/adjavond/projects/malecns/ground_truth/train_gt.feather"
    )
    val_gt_location = "/nrs/funke/adjavond/projects/malecns/ground_truth/val_gt.feather"

    # Check the difference in size between the training and validation sets

    train_gt = pd.read_feather(train_gt_location)
    val_gt = pd.read_feather(val_gt_location)

    print("Number of training samples:", len(train_gt))
    print("Number of validation samples:", len(val_gt))
    print("Total number of samples:", len(train_gt) + len(val_gt))

    print("Training fraction:", len(train_gt) / (len(train_gt) + len(val_gt)))
    print("Validation fraction:", len(val_gt) / (len(train_gt) + len(val_gt)))

    rewrite = False
    for df in [train_gt, val_gt]:
        if "neurotransmitter" not in train_gt.columns:
            # Rewrite the ground truth with the neurotransmitter column
            df["neurotransmitter"] = df["nt_name"].astype("category").cat.codes
            rewrite = True
    if rewrite:
        print("Rewriting ground truth")
        train_gt.to_feather(train_gt_location)
        val_gt.to_feather(val_gt_location)
