# Male CNS

The MaleCNS dataset has been fully collected, and ground truth and synapse locations found.
The purpose of this script is to create train/val splits for training a model to predict neurortansmitter type from a volume cropped around a synapse.

To avoid leaking information, we split the data along body IDs, ensuring that no body ID appears in both the training and validation sets.
We then split the body IDs, stratified by neurotransmitter type, into training and validation sets.

We propagate this split to the synapses.
The split is reproducible, as we set a random seed.

Some things to keep in mind:
    - While the final (synapse) data is not perfectly stratified by type, it is close enough for our purposes.
    - The dataset is heavily imbalanced; for example the "nitric oxide" neurotransmitter only has 4 neurons total. Only one of them is in the validation set.
    - We are assuming Dale's law.


Design decisions: 
Need to decide which neurotransmitters to include.
    - Probably: ach, glut, gaba, hist, oct, 5HT, dopamine
Need to decide on an evidence confidence filter for the groundtruth 
    - level 3, probably
How should the groundtruth data be split?
    - Split on neurons, or split on cell types?
        - which ones?
    - Should we exclude the optic(R) entirely?
Is it sufficient to center on our presynapse annotation?
    - (Keep in mind that it is further from the PSD than the FAFB presynapses are.)
Do we need to filter the tbars by tbar confidence?  (Apparently optic lobe used 0.9)
    - Let's not.


## References
[VNC](https://elifesciences.org/reviewed-preprints/97769#s2)
[Optic Lobe](https://pmc.ncbi.nlm.nih.gov/articles/PMC11042306/pdf/nihpp-2024.04.16.589741v2.pdf)
[FAFB, HemiBrain](https://www.cell.com/cell/fulltext/S0092-8674(24)00307-6)
[Ground truth](https://github.com/funkelab/drosophila_neurotransmitters)


## Setup
This has been tested on a Linux machine.

Install [`pixi`](https://pixi.sh/v0.22.0/).
To split the data: `pixi run split -c config.yaml`
To train the model: `pixi run train -c config.yaml` 
To validate the model: `pixi run validate -c config.yaml`
To run inference: `pixi run infer -c config.yaml`

All configuration (where files go, how to split, etc.) goes into the configuration.
