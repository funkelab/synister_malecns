import pyarrow.feather as feather
import pandas as pd


if __name__ == "__main__":
    gt_data = pd.read_csv('notebooks/malecns-2025-06-18-79f9a4-unlocked-bates-2025-08-25-min-evidence-3-type-nt-groundtruth.csv')

    nt_cols = ['acetylcholine', 'glutamate', 'gaba', 'glycine', 'dopamine', 'serotonin', 'octopamine',
               'tyramine', 'histamine', 'nitric_oxide']

    # # Load yakuba body IDs and types
    body_df = pd.read_csv('notebooks/neurons.csv')
    body_df = body_df.rename(columns={'bodyId': 'body'})

    # consolidate various type columns into 'cell_type'
    body_df['cell_type'] = body_df['type']
    gt_data['cell_type'] = gt_data['mcns_type']

    merged = body_df.merge(gt_data, 'inner', on='cell_type')
    assert not merged['body'].duplicated().any()

    print(merged['superclass'].value_counts())

    merged['nt_name'] = merged['ground_truth']
    print(merged['nt_name'].value_counts())

    # # Apply ground truth NT to synapse points (tbars only)
    # pp = '/groups/flyem/data/scratchspace/flyemflows/yakuba/snapshots/2025-04-18-5cf25a-unlocked/flat-connectome/syn-points-2025-04-18-5cf25a-unlocked-minconf-0.4.feather'
    # pp = '/groups/flyem/data/scratchspace/flyemflows/yakuba/snapshots/2026-03-12-18a9f7-unlocked/flat-connectome/syn-points-2026-03-12-18a9f7-unlocked-minconf-0.4.feather'
    pp = '/groups/flyem/data/scratchspace/flyemflows/yakuba/snapshots/2026-07-22-55a8fa-unlocked/flat-connectome/syn-points-2026-07-22-55a8fa-unlocked-minconf-0.4.feather'
    point_df = feather.read_feather(pp)

    tbar_df = point_df.query('kind == "PreSyn"').reset_index()
    feather.write_feather(tbar_df, 'yakuba-tbars-2026-07-22.feather')
    print(tbar_df.shape)

    tbar_gt_df = tbar_df.merge(merged[['body', 'cell_type', 'nt_name']], 'inner', on='body')

    print(tbar_gt_df.shape)
    print(tbar_gt_df['nt_name'].value_counts())

    feather.write_feather(tbar_gt_df, 'yakuba-tbars-neurotransmitter-groundtruth-2026-07-22.feather')

    # # prepare updated tbars for full inference - n/a
    # pp = '/groups/flyem/data/scratchspace/flyemflows/yakuba/snapshots/2025-05-02-9e9f55-unlocked/flat-connectome/syn-points-2025-05-02-9e9f55-unlocked-minconf-0.4.feather'
    # point_df = feather.read_feather(pp)

    # tbar_df = point_df.query('kind == "PreSyn"').reset_index()
    # feather.write_feather(
    #     tbar_df, '/nrs/flyem/huangg/yakuba/synister/ground_truth/yakuba-tbars-2025-05-17.feather')
