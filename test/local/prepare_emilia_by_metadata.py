# Emilia Dataset: https://huggingface.co/datasets/amphion/Emilia-Dataset/tree/fc71e07
# if use updated new version, i.e. WebDataset, feel free to modify / draft your own script

# generate audio text map for Emilia ZH & EN
# evaluate for vocab size

import os
import sys
import glob
import pdb
sys.path.append(os.getcwd())

import json
import csv
from importlib.resources import files
from tqdm import tqdm
from datasets import Dataset as Dataset_
from datasets.arrow_writer import ArrowWriter

def main():
    assert tokenizer in ["pinyin", "char"]
    result = []
    duration_list = []

    sets = set()
    metadata = f"{save_dir}/metadata.csv"
    with open(metadata, mode="r", newline="", encoding="utf-8-sig") as fin_csv:
        reader = csv.reader(fin_csv, delimiter="|")
        next(reader)  # Skip the header row
        for row in reader:
            sets.add(row[0])
    train_dataset = Dataset_.from_file("data/Emilia_ZH_EN_pinyin/raw.arrow")
    for item in tqdm(train_dataset):
        item['audio_path'] = item['audio_path'].replace("/nlp_group/tts/", "")
        # pdb.set_trace()
        if item['audio_path'] in sets:
            result.append(item)
            duration_list.append(item['duration'])
        #else:
        #    print(item)
        

    with ArrowWriter(path=f"{save_dir}/raw.arrow") as writer:
        for line in tqdm(result, desc="Writing to raw.arrow ..."):
            writer.write(line)

    # dup a json separately saving duration in case for DynamicBatchSampler ease
    with open(f"{save_dir}/duration.json", "w", encoding="utf-8") as f:
        json.dump({"duration": duration_list}, f, ensure_ascii=False)


    print(f"\nFor {dataset_name}, sample count: {len(result)}")
    print(f"For {dataset_name}, total {sum(duration_list)/3600:.2f} hours")


if __name__ == "__main__":
    max_workers = 128

    tokenizer = "pinyin"  # "pinyin" | "char"
    polyphone = True

    langs = ["ZH", "EN"]
    dataset_name = f"Emilia_{'_'.join(langs)}_debug_{tokenizer}"
    save_dir = str(files("f5_tts").joinpath("../../")) + f"/data/{dataset_name}"
    print(f"\nPrepare for {dataset_name}, will save to {save_dir}\n")

    main()

    # Emilia               ZH & EN
    # samples count       37837916   (after removal)
    # pinyin vocab size       2543   (polyphone)
    # total duration      95281.87   (hours)
    # bad zh asr cnt        230435   (samples)
    # bad en asr cnt         37217   (samples)

    # vocab size may be slightly different due to jieba tokenizer and pypinyin (e.g. way of polyphoneme)
    # please be careful if using pretrained model, make sure the vocab.txt is same
