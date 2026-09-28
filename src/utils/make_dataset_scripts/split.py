import random
import os
from tqdm import tqdm

merged_lists = os.listdir('/path/to/data_prep/file_lists/merged')
for file in merged_lists[:1]:
    if file.endswith('_list.txt'):
        with open(f'/path/to/data_prep/file_lists/merged/{file}', 'r') as fid:
            lines = fid.readlines()
        random.shuffle(lines)

        val_count = 50000
        f1 = open(f'/path/to/data_prep/file_lists/merged/split/{file[:-4]}_train.txt', 'w')
        f2 = open(f'/path/to/data_prep/file_lists/merged/split/{file[:-4]}_val.txt', 'w')
        for line in tqdm(lines[:val_count]):
            f2.write(line)
        for line in tqdm(lines[val_count:]):
            f1.write(line)


    # with open('list.txt', 'r') as fid:
    #     lines = fid.readlines()
    # random.shuffle(lines)

    # val_count = 50000
    # f1 = open('list_train.txt', 'w')
    # f2 = open('list_val.txt', 'w')
    # for line in lines[:val_count]:
    #     f2.write(line)
    # for line in lines[val_count:]:
    #     f1.write(line)
