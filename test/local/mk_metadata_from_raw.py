#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright 2021 Tencent Inc. (Author: Yougen Yuan).
# Apach 2.0

import argparse
import sys
import os
import json
import glob
from pathlib import Path
from tqdm import tqdm
import pdb
from datasets import Dataset as Dataset_

#-----------------------------------------------------------------------------#
#                              UTILITY FUNCTIONS                              #
#-----------------------------------------------------------------------------#


def check_argv():
    """Check the command line arguments."""
    parser = argparse.ArgumentParser(
        description="", add_help=False)
    parser.add_argument("inputs", type=str, help="the archive filename")
    parser.add_argument("dataset_dir", type=str, help="the archive filename")
    parser.add_argument("outputs", type=str, help="the archive filename")
    parser.add_argument("filterd_text", type=str, help="the archive filename")
    if len(sys.argv) != 5:
        parser.print_help()
        sys.exit(1)
    return parser.parse_args()


#-----------------------------------------------------------------------------#
#                                MAIN FUNCTION                                #
#-----------------------------------------------------------------------------#


def main():
    args = check_argv()
    dataset_dir = args.dataset_dir

    text_dict = {}
    langs = ["ZH", "EN"]
    for lang in langs:
        dataset_path = Path(os.path.join(dataset_dir, lang))
        for audio_jsonl in glob.glob(os.path.join(dataset_path, "*.jsonl_v1")):
            with open(audio_jsonl, "r") as f:
                lines = f.readlines()
                for line in tqdm(lines, desc=f"{audio_jsonl}"):
                    obj = json.loads(line)
                    text_dict[obj["id"]] = obj["text"] 
    text_list = list(text_dict.keys())
    print("text_dict has the size of %d" % len(text_list)) 
 

    fout_text = open(args.filterd_text, mode="w", encoding="utf-8")
    fout_csv = open(args.outputs, mode="w", encoding="utf-8")
    fout_csv.write("audio_file|text\n")

    print("Reading: ", args.inputs)
    train_dataset = Dataset_.from_file(args.inputs)
    #pdb.set_trace()
    for item in tqdm(train_dataset):
        #print(item)
        try:
            audio_path = item['audio_path'].replace("/nlp_group/tts/", "")
            id = audio_path.split("/")[-1].split(".")[0]
            text = text_dict[id]
        except Exception as e:
            print(e)
            continue
        fout_text.write(id+"\t"+text+"\n")
        fout_csv.write(audio_path+"|"+text+"\n")
        fout_text.flush()
        fout_csv.flush()
    fout_text.close()
    fout_csv.close()


if __name__ == "__main__":
    main()
