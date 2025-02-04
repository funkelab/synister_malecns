import pandas as pd
from pathlib import Path
import numpy as np


def get_output(eval_dir):
    output_files = list(eval_dir.glob("*.feather"))
    all_outputs = []
    for output_file in sorted(output_files):
        all_outputs.append(pd.read_feather(output_file))
    all_outputs = pd.concat(all_outputs)
    return all_outputs


if __name__ == '__main__':
    # first run distributed inference as array job: see run_inference.sh

    # aggregate predictions
    output_dir = Path('/nrs/flyem/huangg/malecns/infer')
    pred = get_output(output_dir)

    # check against full synapse data ids
    full_fn = ('/groups/flyem/data/scratchspace/flyemflows/'
               'cns-full/neurotransmitters/syn_v5.2_tbars.feather')
    full = pd.read_feather(full_fn)
    assert np.array_equal(full['point_id'].values,
                          pred['id'].values)

    # add train/validation split column
    gt_fn = ('/nrs/funke/adjavond/projects/malecns/'
             'ground_truth/train_gt.feather')
    gt = pd.read_feather(gt_fn)
    val_fn = ('/nrs/funke/adjavond/projects/malecns/'
              'ground_truth/val_gt.feather')
    val = pd.read_feather(val_fn)

    split_gt = pd.DataFrame(
        {'point_id': gt['point_id'].values,
         'split': 'train'})
    split_val = pd.DataFrame(
        {'point_id': val['point_id'].values,
         'split': 'validation'})
    split = pd.concat((split_gt, split_val))

    pred.rename(columns={'id': 'point_id'}, inplace=True)
    split.set_index('point_id', inplace=True)
    pred.set_index('point_id', inplace=True)
    pred = pred.join(split, how='left')
    pred.reset_index(inplace=True)

    # rename for stuart
    nt = [
        "acetylcholine",
        "dopamine",
        "gaba",
        "glutamate",
        "histamine",
        "octopamine",
        "serotonin",
    ]
    for ii in range(len(nt)):
        pred.rename(columns={nt[ii]: f'nt_{nt[ii]}_prob'}, inplace=True)

    # save full predictions
    pred.to_feather('/nrs/flyem/huangg/malecns/syn_v5.2_nt_predictions.feather')
