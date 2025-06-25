import logging
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm
import zarr
import hydra
import hydra.utils as hu
from omegaconf import DictConfig
from torch import nn
import umap


class ZarrDataset(torch.utils.data.Dataset):
    def __init__(self, zarr_array, locations, ids, shape=(64, 64, 64), transform=None):
        self.zarr_array = zarr_array
        self.locations = locations
        self.ids = ids
        assert len(locations) == len(ids)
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
        this_id = int(self.ids[idx])
        if self.transform:
            return self.transform(array), this_id
        return array, this_id


class Transform:
    def __init__(self, mean, std, max_value=255):
        self.mean = mean
        self.std = std
        self.max_value = max_value

    def __call__(self, sample):
        return torch.from_numpy(
            ((sample / self.max_value) - self.mean) / self.std
        ).float()


def save_output(results, identifiers, class_names_ordered, output_file):
    to_out = pd.DataFrame(np.vstack(results), columns=class_names_ordered)
    to_out["id"] = np.hstack(identifiers)
    to_out.to_feather(output_file)


@torch.no_grad()
def validate(
    model,
    val_gt_location,
    container,
    dataset,
    num_transmitters: int = 6,
    experiment_dir: str = None,
    checkpoint_number=160000,
    nt_name="nt_name",
    point_id="point_id",
    num_workers=2,
    input_shape=(80, 80, 80),
    batch_size=32,
    num_output_splits=10,
    num_partitions: int = 1,
    partition_id: int = 1,
    output_dir: str = None,
):
    import seaborn as sns
    import matplotlib.pyplot as plt

    experiment_dir = Path(experiment_dir)
    checkpoint_dir = experiment_dir / "checkpoints"
    checkpoint = f"{checkpoint_dir}/model_checkpoint_{checkpoint_number}"
    assert Path(checkpoint).exists(), f"Checkpoint {checkpoint} does not exist"

    logging.info("Reading data...")
    df = pd.read_feather(val_gt_location)

    train_fn = '/nrs/funke/adjavond/projects/malecns/ground_truth/train_gt.feather'
    train = pd.read_feather(train_fn)
    val_fn = '/nrs/funke/adjavond/projects/malecns/ground_truth/val_gt.feather'
    val = pd.read_feather(val_fn)

    neurotransmitters = [
        "acetylcholine",
        "dopamine",
        "gaba",
        "glutamate",
        "histamine",
        "octopamine",
        "serotonin",
    ]

    # Validation sampling
    sampled_dfs = []
    for nt in neurotransmitters:
        filtered = train[train[nt] == True]
        sampled = filtered.sample(n=1000, replace=False)
        sampled["label"] = nt
        sampled_dfs.append(sampled)

    sampled_df = pd.concat(sampled_dfs, ignore_index=True)
    locations = sampled_df[["z", "y", "x"]].values
    point_ids = sampled_df[point_id].values
    labels = sampled_df["label"].values

    if nt_name is not None:
        class_names_ordered = sorted(df[nt_name].unique())
        assert len(class_names_ordered) == num_transmitters
    else:
        class_names_ordered = neurotransmitters

    if num_partitions > 1:
        num_samples = len(locations)
        samples_per_partition = np.ceil(num_samples / num_partitions).astype(int)
        start_idx = (partition_id - 1) * samples_per_partition
        end_idx = min(start_idx + samples_per_partition, num_samples)
        locations = locations[start_idx:end_idx, :]
        point_ids = point_ids[start_idx:end_idx]
        labels = labels[start_idx:end_idx]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu")["model_state_dict"])
    num_gpus = torch.cuda.device_count()
    logging.info(f"There are {num_gpus} GPUs available")
    model.to(device)
    if num_gpus > 1:
        model = nn.DataParallel(model, device_ids=list(range(num_gpus)))
    model.eval()

    z = zarr.open(container, mode="r")[dataset]
    assert isinstance(z, zarr.core.Array)
    datatype = z.dtype
    max_value = np.iinfo(datatype).max
    transform = Transform(mean=0.5, std=0.5, max_value=max_value)

    # ---- Validation ----
    features_list = []
    def hook_fn(module, input, output):
        features_list.append(output.detach().cpu())

    hook = model.classifier[-2].register_forward_hook(hook_fn)

    val_dataset = ZarrDataset(z, locations, point_ids, shape=input_shape, transform=transform)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        drop_last=False, num_workers=num_workers * max(1, num_gpus),
    )

    all_preds, all_ids = [], []

    for inputs, ids in tqdm(val_loader, total=len(val_loader)):
        inputs = inputs.to(device)
        outputs = model(inputs)
        outputs = torch.nn.functional.softmax(outputs, dim=1)
        pred_indices = outputs.argmax(dim=1).cpu().numpy()
        ids = ids.cpu().numpy().astype(np.int64)
        pred_labels = [class_names_ordered[i] for i in pred_indices]
        all_preds.extend(pred_labels)
        all_ids.extend(ids)

    hook.remove()
    features_all = torch.cat(features_list, dim=0).numpy()
    print(f"Validation features shape: {features_all.shape}")

    # ---- Training ----
    print("Extracting training features...")

    sampled_train_dfs = []
    for nt in neurotransmitters:
        filtered = train[train[nt] == True]
        sampled = filtered.sample(n=1000, replace=False)
        sampled["label"] = nt
        sampled_train_dfs.append(sampled)

    train_sampled_df = pd.concat(sampled_train_dfs, ignore_index=True)
    train_locations = train_sampled_df[["z", "y", "x"]].values
    train_point_ids = train_sampled_df[point_id].values
    train_labels = train_sampled_df["label"].values

    train_dataset = ZarrDataset(z, train_locations, train_point_ids, shape=input_shape, transform=transform)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=False,
        drop_last=False, num_workers=num_workers * max(1, num_gpus),
    )

    train_features_list = []
    def hook_fn_train(module, input, output):
        train_features_list.append(output.detach().cpu())

    hook = model.classifier[-2].register_forward_hook(hook_fn_train)

    for inputs, ids in tqdm(train_loader, total=len(train_loader)):
        inputs = inputs.to(device)
        _ = model(inputs)

    hook.remove()
    train_features_all = torch.cat(train_features_list, dim=0).numpy()
    print(f"Training features shape: {train_features_all.shape}")

    # ---- UMAP and Plotting ----
    print("Running UMAP...")
    reducer = umap.UMAP(n_components=2, random_state=42)

    # Combine both sets for fitting
    combined_features = np.vstack([train_features_all, features_all])
    embedding = reducer.fit_transform(combined_features)

    # Split back into training and validation
    train_embedding = embedding[:len(train_features_all)]
    val_embedding = embedding[len(train_features_all):]

    df_val_umap = pd.DataFrame(val_embedding, columns=["UMAP1", "UMAP2"])
    df_val_umap["True Label"] = labels
    df_val_umap["Set"] = "Validation"

    df_train_umap = pd.DataFrame(train_embedding, columns=["UMAP1", "UMAP2"])
    df_train_umap["True Label"] = train_labels
    df_train_umap["Set"] = "Training"

    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharex=True, sharey=True)

    sns.scatterplot(
        ax=axes[0], x="UMAP1", y="UMAP2",
        hue="True Label", data=df_train_umap,
        palette="Set2", s=25, alpha=0.8
    )
    axes[0].set_title("UMAP Projection - Training Set")
    axes[0].legend().remove()

    sns.scatterplot(
        ax=axes[1], x="UMAP1", y="UMAP2",
        hue="True Label", data=df_val_umap,
        palette="Set2", s=25, alpha=0.8
    )
    axes[1].set_title("UMAP Projection - Validation Set")
    axes[1].legend(title="Neurotransmitter", bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.tight_layout()
    plt.savefig("umap_comparison.pdf", format = "pdf", bbox_inches = "tight")
    plt.show()


  


@hydra.main(config_path="../config", config_name="validate")
def main(cfg: DictConfig):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    # Remove logging from gunpowder
    logging.getLogger("gunpowder").setLevel(logging.WARNING)

    # Load the model
    model = hu.instantiate(cfg.model, _convert_="partial")
    # training data
    validation_data = cfg.gt.val

    num_partitions = 1
    partition_id = 1
    if "num_partitions" in cfg:
        num_partitions = cfg.num_partitions
    if "partition_id" in cfg:
        partition_id = cfg.partition_id
    output_dir = None
    if "output_dir" in cfg:
        output_dir = cfg.output_dir

    # run validation
    validate(
        model=model,
        # Get the data location
        val_gt_location=validation_data,
        **cfg.validate,
        num_partitions=num_partitions,
        partition_id=partition_id,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()




    
