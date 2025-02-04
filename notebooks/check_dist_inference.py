import pandas as pd
from pathlib import Path
import numpy as np
import subprocess


def get_output(eval_dir):
    output_files = list(eval_dir.glob("*.feather"))
    all_outputs = []
    for output_file in sorted(output_files):
        all_outputs.append(pd.read_feather(output_file))
    all_outputs = pd.concat(all_outputs)
    return all_outputs


if __name__ == '__main__':
    base_output_dir = '/nrs/flyem/huangg/malecns/test/'
    cmd = "pixi run python scripts/03_inference.py"

    # check partitioning on validation data generates correct results
    output_dir = f'{base_output_dir}/val_test'

    subprocess.run(f'{cmd} +output_dir={output_dir} '
                   '+num_partitions=10000 +partition_id=5', shell=True)

    eval_dir = Path(output_dir)
    output = get_output(eval_dir)
    expected_size = 294
    expected_start = 1176
    assert output.shape[0] == 294

    df = pd.read_feather(
        ('/nrs/funke/adjavond/projects/malecns/ground_truth/'
         'val_gt.feather'))
    assert np.array_equal(
        output['id'].values,
        df['point_id'][expected_start:expected_start + expected_size].values)

    nt = [
        "acetylcholine",
        "dopamine",
        "gaba",
        "glutamate",
        "histamine",
        "octopamine",
        "serotonin",
    ]

    pred = output[nt].values
    single_pred = (pred >= (np.amax(pred, axis=1)[:, np.newaxis] - 1e-6))

    gt = df[nt][expected_start:expected_start + expected_size].values
    for ii in range(gt.shape[1]):
        acc = np.mean(single_pred[:, ii] == gt[:, ii])
        print(f'{nt[ii]:<15}: {acc}')

    # check inference on small test data
    output_dir = f'{base_output_dir}/infer_test'

    subprocess.run(f'{cmd} +output_dir={output_dir} '
                   '+infer=test '
                   'validate.num_output_splits=2', shell=True)

    eval_dir = Path(output_dir)
    output = get_output(eval_dir)

    df = pd.read_feather(
        '/groups/flyem/home/huangg/proj/nt_pred/test_tbars.feather')
    assert output.shape[0] == df.shape[0], \
        f'expected: {df.shape[0]}, actual: {output.shape[0]}'

    # check partitioning on small test data
    output_dir = f'{base_output_dir}/dist_infer_test'
    for ii in range(4):
        subprocess.run(f'{cmd} +output_dir={output_dir} '
                       '+infer=test '
                       '+num_partitions=4 '
                       f'+partition_id={ii+1} '
                       'validate.num_output_splits=1', shell=True)

    eval_dir = Path(output_dir)
    output_dist = get_output(eval_dir)

    assert np.array_equal(output['id'].values, output_dist['id'].values)
    assert np.allclose(output[nt].values, output_dist[nt].values,
                       atol=1e-4)
