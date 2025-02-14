output_dir=/nrs/flyem/huangg/malecns/infer

bsub -J "nt_inference[1-400]" -P flyem \
     -n 6 -gpu "num=1" -q gpu_l4 \
     "pixi run python scripts/03_inference.py +output_dir=$output_dir +infer=full +num_partitions=400 +partition_id=\$LSB_JOBINDEX >& logs/\$LSB_JOBINDEX.txt"
