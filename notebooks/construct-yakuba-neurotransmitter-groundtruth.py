import pyarrow.feather as feather
import pandas as pd


if __name__ == "__main__":
    # # Load the Funkelab groundtruth table (cell types -> NT)

    # https://github.com/funkelab/drosophila_neurotransmitters
    gt_data = pd.read_csv('../drosophila_neurotransmitters/gt_data.csv')

    nt_cols = ['acetylcholine', 'glutamate', 'gaba', 'glycine', 'dopamine', 'serotonin', 'octopamine',
               'tyramine', 'histamine', 'nitric_oxide']

    # Drop larval data
    gt_data = gt_data.query('species == "adult_drosophila_melanogaster"')

    # drop rows which have only "negative evidence"
    gt_data = gt_data.loc[(gt_data[nt_cols] == 1).any(axis=1)]

    # If we have some stronger evidence and some weaker evidence, assume the weaker evidence is wrong.
    # (Of course both could be correct, but I'm going to assume Dale's law is generally correct.)
    gt_data = gt_data.sort_values('neurotransmitter_verified_confidence', 
                                  ascending=False).drop_duplicates('cell_type')

    # Also drop rows in which the evidence suggests multiple neurotransmitters.
    # We can't really use those neurons for training.
    gt_data = gt_data.loc[(gt_data[nt_cols] == 1).sum(axis=1) == 1]

    assert not gt_data['cell_type'].duplicated().any()
    print(gt_data.shape)
    print(gt_data[nt_cols].idxmax(axis=1).value_counts())

    # Exclude low-confidence evidence
    gt_data = gt_data.query('neurotransmitter_verified_confidence >= 3')

    # # Are there any cells with conflicting evidence?
    valid_nt = gt_data.groupby('cell_type')[nt_cols].agg(lambda x: False if set(x) >= {1, -1} else True)
    inconsistencies = valid_nt.loc[~valid_nt.all(axis=1), ~valid_nt.all(axis=0)]
    print(inconsistencies)
    print(gt_data.query('cell_type in @inconsistencies.index').sort_values('cell_type'))

    # # Load yakuba body IDs and types
    body_df = pd.read_csv('notebooks/neurons.csv')
    body_df = body_df.rename(columns={'bodyId': 'body'})

    # consolidate various type columns into 'cell_type'
    body_df['cell_type'] = body_df['type']

    merged = body_df.merge(gt_data, 'inner', on='cell_type')
    assert not merged['body'].duplicated().any()

    print(merged['region'].value_counts())

    merged['nt_name'] = merged[nt_cols].idxmax(axis=1)
    print(merged['nt_name'].value_counts())
    print(merged['neurotransmitter_verified_confidence'].value_counts().sort_index())

    # # Apply ground truth NT to synapse points (tbars only)
    # pp = '/groups/flyem/data/scratchspace/flyemflows/yakuba/snapshots/2025-04-18-5cf25a-unlocked/flat-connectome/syn-points-2025-04-18-5cf25a-unlocked-minconf-0.4.feather'
    # pp = '/groups/flyem/data/scratchspace/flyemflows/yakuba/snapshots/2026-03-12-18a9f7-unlocked/flat-connectome/syn-points-2026-03-12-18a9f7-unlocked-minconf-0.4.feather'
    pp = '/groups/flyem/data/scratchspace/flyemflows/yakuba/snapshots/2026-07-22-55a8fa-unlocked/flat-connectome/syn-points-2026-07-22-55a8fa-unlocked-minconf-0.4.feather'
    point_df = feather.read_feather(pp)

    tbar_df = point_df.query('kind == "PreSyn"').reset_index()
    feather.write_feather(tbar_df, 'yakuba-tbars-2026-07-22.feather')
    print(tbar_df.shape)

    tbar_gt_df = tbar_df.merge(merged[['body', 'cell_type', 'neurotransmitter_verified_confidence', 'nt_name', *nt_cols]], 'inner', on='body')
    # Binarize
    tbar_gt_df[nt_cols] = (tbar_gt_df[nt_cols] == 1)

    print(tbar_gt_df.shape)
    print(tbar_gt_df['nt_name'].value_counts())

    feather.write_feather(tbar_gt_df, 'yakuba-tbars-neurotransmitter-groundtruth-2026-07-22.feather')

    # # prepare updated tbars for full inference - n/a
    # pp = '/groups/flyem/data/scratchspace/flyemflows/yakuba/snapshots/2025-05-02-9e9f55-unlocked/flat-connectome/syn-points-2025-05-02-9e9f55-unlocked-minconf-0.4.feather'
    # point_df = feather.read_feather(pp)

    # tbar_df = point_df.query('kind == "PreSyn"').reset_index()
    # feather.write_feather(
    #     tbar_df, '/nrs/flyem/huangg/yakuba/synister/ground_truth/yakuba-tbars-2025-05-17.feather')
