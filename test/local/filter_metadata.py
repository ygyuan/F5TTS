#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright 2021 Tencent Inc. (Author: Yougen Yuan).
# Apach 2.0

import argparse
import sys
import os
import csv
import json
import re
import string
import pdb

from zhon.hanzi import punctuation
punctuation_all = punctuation + string.punctuation

def is_all_chinese(strs):
    for _char in strs:
        if not '\u4e00' <= _char <= '\u9fa5':
            return False
    return True


def is_all_chinese(strs):
    for _char in strs:
        if not '\u4e00' <= _char <= '\u9fa5':
            return False
    return True


def is_all_english(strs):
    import string
    for i in strs:
        if i not in string.ascii_lowercase + string.ascii_uppercase:
            return False
    return True


def is_contains_english(str):
    my_re = re.compile(r'[A-Za-z]', re.S)
    res = re.findall(my_re, str)
    if len(res):
        return True
    else:
        return False


#-----------------------------------------------------------------------------#
#                              UTILITY FUNCTIONS                              #
#-----------------------------------------------------------------------------#


def check_argv():
    """Check the command line arguments."""
    parser = argparse.ArgumentParser(
        description="", add_help=False)
    parser.add_argument("inputs", type=str, help="the archive filename")
    parser.add_argument("outputs", type=str, help="the archive filename")
    parser.add_argument("filtered_outputs", type=str, help="the archive filename")
    if len(sys.argv) != 4:
        parser.print_help()
        sys.exit(1)
    return parser.parse_args()


#-----------------------------------------------------------------------------#
#                                MAIN FUNCTION                                #
#-----------------------------------------------------------------------------#


def main():
    args = check_argv()
    csv_file_path = args.inputs
    fout_filted_csv = open(args.filtered_outputs, mode="w", newline="", encoding="utf-8-sig")
    with open(args.outputs, mode="w", newline="", encoding="utf-8-sig") as fout_csv:
        fout_csv.write("audio_file|text\n")
        fout_filted_csv.write("audio_file|text\n")
        with open(args.inputs, mode="r", newline="", encoding="utf-8-sig") as fin_csv:
            reader = csv.reader(fin_csv, delimiter="|")
            next(reader)  # Skip the header row
            for row in reader:
                text = re.sub("([^\u0030-\u0039\u4e00-\u9fa5\u0041-\u005a\u0061-\u007a\u0041-\u007a])", '', row[1])
                text = re.sub('['+ punctuation_all +']+', '', text)
                if is_all_chinese(text) or is_all_english(text):
                    fout_csv.write("|".join(row)+"\n")
                else:
                    #print(text)
                    fout_filted_csv.write("|".join(row)+"\n")
    fout_filted_csv.close()

if __name__ == "__main__":
    main()
