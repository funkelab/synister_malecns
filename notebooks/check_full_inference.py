import pandas as pd
import numpy as np


if __name__ == '__main__':
    # quick sanity check of final predictions - validation accuracy
    val_fn = ('/nrs/funke/adjavond/projects/malecns/'
              'ground_truth/val_gt.feather')
    gt = pd.read_feather(val_fn)

    pred_fn = ('/nrs/flyem/huangg/malecns/syn_v5.2_nt_predictions.feather')
    pred = pd.read_feather(pred_fn)

    nt = [
        "acetylcholine",
        "dopamine",
        "gaba",
        "glutamate",
        "histamine",
        "octopamine",
        "serotonin",
    ]

    nt_probs = [f'nt_{nt[ii]}_prob' for ii in range(len(nt))]

    gt_ids = set(gt['point_id'].values.tolist())
    pred_ids = set(pred['point_id'].values.tolist())

    common_ids = (gt_ids & pred_ids)

    df = pd.DataFrame({'point_id': list(common_ids)})
    df.set_index('point_id', inplace=True)
    gt.set_index('point_id', inplace=True)
    pred.set_index('point_id', inplace=True)

    gt_sub = df.join(gt, how='inner')
    pred_sub = df.join(pred, how='inner')

    pred_sub_values = pred_sub[nt_probs].values
    single_pred = (pred_sub_values >= (
        np.amax(pred_sub_values, axis=1)[:, np.newaxis] - 1e-6))

    gt_sub_values = gt_sub[nt].values
    for ii in range(gt_sub_values.shape[1]):
        acc = np.mean(single_pred[:, ii] == gt_sub_values[:, ii])
        print(f'{nt[ii]:<15}: {acc}')
