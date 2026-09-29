# WebDataset shard preparation

Helpers to turn image archives / directories into WebDataset shards for the
six Med-RADIO streams (`multi_modal`, `CT`, `MRI`, `US`, `Derm`, `Histo`).

Typical flow:

```bash
# 1) List images inside archives (no full extract)
python list_from_archive.py \
  --source_dir /path/to/archives \
  --output_file /path/to/list.txt \
  --modality dataset_name

# 2) Train/val split
python split_train_val.py \
  --input_file /path/to/list.txt \
  --output_dir /path/to/split \
  --val_ratio 0.01

# 3) Write shards
python makeshards.py \
  --input_file /path/to/split/train.txt \
  --output_dir /path/to/shards/train \
  --maxsize 1e9
```

Set `data.roots` / `data.train_dir` in the experiment YAML (or edit defaults in `src/data/wds_streams.py`) (and offline extract configs)
at the resulting shard directories. Replace all `/path/to/...` placeholders with
your local layout.
