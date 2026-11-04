from neuprint import Client, fetch_neurons
import pandas as pd


if __name__ == "__main__":
    cc = Client('neuprint-yakuba.janelia.org', dataset='yakuba-vnc')
    neurons, roi_counts = fetch_neurons()

    neurons.to_csv('neurons.csv', index=False)
