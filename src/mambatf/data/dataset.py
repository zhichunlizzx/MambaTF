#!/usr/bin/env python
# Copyright 2023 Z Zhang

# BioSeq2Seq, Version 1.0;
# you may not use this file except in compliance with the License.
# Use of this code requires following originality guidelines
# and declaring the source of the code.
# email:zhichunli@mail.dlut.edu.cn
# =========================================================================

import torch
from torch.utils.data import Dataset
import numpy as np
from .features import (
    get_input_seq_feature,
    get_target_feature_with_mask,
    get_dna_seq_onehot_encoding,
)

class RD_dataloader(Dataset):
    def __init__(self,
                 samples,
                 reference_genome_file,
                 sequencing_data_file,
                 target_sequencing_file=None,
                 window_width=128,
                 extend=40960,
                 rc=True,
                 nan=None,
                 valid=False,
                 test=False) -> None:
        super().__init__()
        self.samples = samples
        self.reference_genome_file = reference_genome_file
        self.sequencing_data_file = sequencing_data_file
        self.target_sequencing_file = target_sequencing_file
        self.window_width = window_width
        self.extend = extend
        self.nan = nan
        self.valid = valid
        self.test = test
        self.rc = rc

        self.seq_file_num = len(sequencing_data_file[0])

    def __getitem__(self, index):
        seq_id_raw = int(self.samples[index][3])
        # Respect the sample-defined ATAC assignment in column 4.
        # Some legacy sample files contain ids beyond the currently supplied
        # ATAC list, so we keep a modulo fallback instead of crashing.
        seq_id = seq_id_raw % self.seq_file_num
        sample = [[self.samples[index][0], int(self.samples[index][1]), int(self.samples[index][2])]]
        # print(sample, seq_id)
        # print(sample, seq_id)
        # print(sample)
        # if self.valid:
        #     seq_id = 0
        # else:
        #     seq_id = np.random.randint(0, self.seq_file_num)
        # print(self.sequencing_data_file[0][seq_id])
        dna_encoding = np.squeeze(get_dna_seq_onehot_encoding(sample, self.reference_genome_file, extend=self.extend, rc=self.rc), 0)
        seq_feature = np.squeeze(get_input_seq_feature(sample, self.sequencing_data_file[0][seq_id], extend=self.extend, nan=self.nan), 0)
        dna_encoding = torch.from_numpy(dna_encoding).to(torch.float32)
        seq_feature = torch.from_numpy(seq_feature).to(torch.float32)
        
        if not self.test:
            label_entry = self.target_sequencing_file[seq_id]
            target, target_mask = get_target_feature_with_mask(
                sample,
                label_entry["label_files"],
                window_width=self.window_width,
                mean_method='mean',
                nan=self.nan,
            )
            target = np.squeeze(target, 0)
            target_mask = np.squeeze(target_mask, 0)
            target = torch.from_numpy(target).to(torch.float32)
            target_mask = torch.from_numpy(target_mask).to(torch.float32)
            return dna_encoding, seq_feature, target, target_mask, seq_id
        else:
            return dna_encoding, seq_feature, seq_id

    def __len__(self):
        """
        return number of sample.
        """
        return len(self.samples)
    
