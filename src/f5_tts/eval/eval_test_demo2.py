# Evaluate with Seed-TTS testset

import sys
import os

sys.path.append(os.getcwd())

from importlib.resources import files
import numpy as np

from f5_tts.eval.utils_eval import (
    get_pangbai_test,
    run_asr_wer,
    run_asr_wer_detail,
    run_sim,
    run_secs,
    run_dnsmos,
)

rel_path = str(files("f5_tts").joinpath("../../"))

assert(len(sys.argv) == 5)
eval_task = sys.argv[1]  # sim | wer
lang = sys.argv[2]  # zh | en
metalst = sys.argv[3]
gen_wav_dir = sys.argv[4]  # generated wavs

gpus=[0]
test_set = get_pangbai_test(metalst, gen_wav_dir, gpus)

local = True
if local:  # use local custom checkpoint dir
    if lang == "zh":
        asr_ckpt_dir = "/apdcephfs_qy3/share_301069248/users/yougenyuan/tools/huggingface/funasr"  # paraformer-zh dir under funasr
    elif lang == "en":
        asr_ckpt_dir = "/apdcephfs_qy3/share_301069248/users/yougenyuan/tools/huggingface/faster-whisper-large-v3"
else:
    asr_ckpt_dir = ""  # auto download to cache dir

wavlm_ckpt_dir = "/apdcephfs_qy3/share_301069248/users/yougenyuan/tools/huggingface/UniSpeech/wavlm_large_finetune.pth"

# --------------------------- WER ---------------------------

if eval_task == "wer_detail":
    wer_results = []
    wers = []
    subs = []
    dele = []
    inse = []
    for rank, sub_test_set in test_set:
        result = run_asr_wer_detail((rank, lang, sub_test_set, asr_ckpt_dir))
        wer_results.extend(result)

    wer_result_path = f"{gen_wav_dir}/{lang}_wer_results.jsonl"
    with open(wer_result_path, "w") as f:
        for line in wer_results:
            wers.append(line["wer"])
            subs.append(line["subs"])
            dele.append(line["dele"])
            inse.append(line["inse"])

    wer = round(np.mean(wers) * 100, 3)
    print(f"\nTotal {len(wers)} samples")
    print(f"WER      : {wer}%")
    print("subs: ", round(np.mean(subs) * 100, 3), "% dels: ", round(np.mean(dele) * 100, 3), "% inse: ", round(np.mean(inse) * 100, 3), "%")

# --------------------------- SIM ---------------------------

if eval_task == "sim":
    sim_list = []

    for rank, sub_test_set in test_set:
        sim_ = run_sim((rank, sub_test_set, wavlm_ckpt_dir))
        sim_list.extend(sim_)

    sim = round(sum(sim_list) / len(sim_list), 3)
    print(f"\nTotal {len(sim_list)} samples")
    print(f"SIM      : {sim}")

# --------------------------- SECS ---------------------------

if eval_task == "secs":
    secs_list = []

    for rank, sub_test_set in test_set:
        secs_ = run_secs((rank, sub_test_set, wavlm_ckpt_dir))
        secs_list.extend(secs_)

    secs = round(sum(secs_list) / len(secs_list), 3)
    print(f"Total {len(secs_list)} samples")
    print(f"SECS      : {secs}")

# --------------------------- DNSMOS ---------------------------

if eval_task == "dnsmos":
    dnsmos_list = []

    for rank, sub_test_set in test_set:
        dnsmos_ = run_dnsmos((rank, sub_test_set, wavlm_ckpt_dir))
        dnsmos_list.extend(dnsmos_)

    dnsmos = round(sum(dnsmos_list) / len(dnsmos_list), 3)
    print(f"Total {len(dnsmos_list)} samples")
    print(f"DNSMOS      : {dnsmos}")
