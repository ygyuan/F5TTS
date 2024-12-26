#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright 2021 Tencent Inc. (Author: Yougen Yuan).
# Apach 2.0

import argparse
import sys
import os
import json
import pdb
from datasets import Dataset as Dataset_

#-----------------------------------------------------------------------------#
#                              UTILITY FUNCTIONS                              #
#-----------------------------------------------------------------------------#


def check_argv():
    """Check the command line arguments."""
    parser = argparse.ArgumentParser(
        description="", add_help=False)
    parser.add_argument("input_dir", type=str, help="the archive filename")
    if len(sys.argv) != 2:
        parser.print_help()
        sys.exit(1)
    return parser.parse_args()


#-----------------------------------------------------------------------------#
#                                MAIN FUNCTION                                #
#-----------------------------------------------------------------------------#


def main():
    args = check_argv()
    print("Reading: ", args.input_dir)
    rel_data_path = args.input_dir #"data/Emilia_ZH_EN_pinyin"
    train_dataset = Dataset_.from_file(f"{rel_data_path}/raw.arrow")

    #with open(f"{rel_data_path}/duration.json", "r", encoding="utf-8") as f:
    #    data_dict = json.load(f)
    #durations = data_dict["duration"]
    # pdb.set_trace()

    output_file = os.path.join(rel_data_path, "data.csv")
    train_dataset.to_csv(output_file)


if __name__ == "__main__":
    main()
