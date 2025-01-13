# %%
# Notebook to see whether we can correctly see the data that we need to use
# %%
import pandas as pd
import matplotlib.pyplot as plt

# %%
gt_location = "/groups/flyem/data/scratchspace/flyemflows/cns-full/neurotransmitters/malecns-tbars-neurotransmitter-groundtruth-2024-12-17.feather"

# %% Open the data as read-only
gt = pd.read_feather(gt_location)
# %%
gt.head()
# %%
gt.nt_name.value_counts()
# %%
len(gt)
# %%
gt[gt.nt_name == "nitric_oxide"].body.value_counts()
# %%
full_location = "/groups/flyem/data/scratchspace/flyemflows/cns-full/neurotransmitters/malecns-tbars-2024-12-17.feather"
# read full data in read-only mode
full = pd.read_feather(full_location)
# %%
full.head()
# %%
len(full)
# %%
gt.head()
# %%
import gunpowder as gp

raw = gp.ArrayKey("raw")
resolution = 1
voxel_size = gp.Coordinate(1, 1, 1) * resolution
input_size = gp.Coordinate(80, 80, 80)
input_size_nm = input_size * voxel_size

source = gp.ZarrSource(
    "/nrs/flyem/render/n5/Z0720_07m_CNS-dvid-coords.n5",
    datasets={
        raw: "s0",
    },
    array_specs={raw: gp.ArraySpec(interpolatable=True, voxel_size=voxel_size)},
)

# %%
pipeline = source

pipeline += gp.SpecifiedLocation(
    gt[["z", "y", "x"]].values * resolution,
    choose_randomly=True,
)


request = gp.BatchRequest()
request.add(raw, input_size_nm)


# %%
with gp.build(pipeline):
    for i in range(10):
        batch = pipeline.request_batch(request)
        plt.imshow(batch[raw].data[:, 40, :], cmap="gray")
        plt.show()


# %%
