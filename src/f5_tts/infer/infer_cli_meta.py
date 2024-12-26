import argparse
import codecs
import os
import re
from importlib.resources import files
from pathlib import Path
import time
import pdb

import numpy as np
import soundfile as sf
import tomli
from cached_path import cached_path

from f5_tts.infer.utils_infer import (
    infer_process,
    load_model,
    load_vocoder,
    preprocess_ref_audio_text,
    remove_silence_for_generated_wav,
)
from f5_tts.model import DiT, UNetT

parser = argparse.ArgumentParser(
    prog="python3 infer-cli_meta.py",
    description="Commandline interface for E2/F5 TTS with Advanced Batch Processing.",
    epilog="Specify options above to override one or more settings from config.",
)
parser.add_argument(
    "-c",
    "--config",
    help="Configuration file. Default=infer/examples/basic/basic_meta.toml",
    default=os.path.join(files("f5_tts").joinpath("infer/examples/basic"), "basic_meta.toml"),
)
parser.add_argument(
    "-m",
    "--model",
    help="F5-TTS | E2-TTS",
)
parser.add_argument(
    "-p",
    "--ckpt_file",
    help="The Checkpoint .pt",
)
parser.add_argument(
    "-v",
    "--vocab_file",
    help="The vocab .txt",
)
parser.add_argument(
    "--metalst",
    help="The meta .lst",
)
parser.add_argument(
    "-o",
    "--output_dir",
    type=str,
    help="Path to output folder..",
)
parser.add_argument(
    "--remove_silence",
    help="Remove silence.",
)
parser.add_argument("--vocoder_name", type=str, default="vocos", choices=["vocos", "bigvgan"], help="vocoder name")
parser.add_argument(
    "--speed",
    type=float,
    default=1.0,
    help="Adjust the speed of the audio generation (default: 1.0)",
)
parser.add_argument(
    "--nfe_step",
    type=int,
    default=16,
    help="Adjust the speed of the audio generation (default: 1.0)",
)

args = parser.parse_args()

config = tomli.load(open(args.config, "rb"))

# patches for pip pkg user
model = args.model if args.model else config["model"]
ckpt_file = args.ckpt_file if args.ckpt_file else ""
vocab_file = args.vocab_file if args.vocab_file else ""
metalst = args.metalst if args.metalst else ""
output_dir = args.output_dir if args.output_dir else config["output_dir"]
remove_silence = args.remove_silence if args.remove_silence else config["remove_silence"]
speed = args.speed

nfe_step = args.nfe_step #16
cfg_strength = 2.0 
sway_sampling_coef = -1.0
fix_duration = None 


# spectrogram_path = Path(output_dir) / "infer_cli_out.png"
if args.vocoder_name == "vocos":
    vocoder_local_path = "/apdcephfs_qy3/share_301069248/users/yougenyuan/software/github/F5-TTS/checkpoints/vocos-mel-24khz"
elif args.vocoder_name == "bigvgan":
    vocoder_local_path = "/apdcephfs_qy3/share_301069248/users/yougenyuan/software/github/F5-TTS/checkpoints/bigvgan_v2_24khz_100band_256x"
mel_spec_type = args.vocoder_name

vocoder = load_vocoder(vocoder_name=mel_spec_type, is_local=True, local_path=vocoder_local_path)


# load models
if model == "F5-TTS":
    model_cls = DiT
    model_cfg = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
    if ckpt_file == "":
        if args.vocoder_name == "vocos":
            repo_name = "F5-TTS"
            exp_name = "F5TTS_Base"
            ckpt_step = 1200000
            #ckpt_file = str(cached_path(f"hf://SWivid/{repo_name}/{exp_name}/model_{ckpt_step}.safetensors"))
            ckpt_file = f"ckpts/{exp_name}/model_{ckpt_step}.pt"  # .pt | .safetensors; local path
        elif args.vocoder_name == "bigvgan":
            repo_name = "F5-TTS"
            exp_name = "F5TTS_Base_bigvgan"
            ckpt_step = 1250000
            #ckpt_file = str(cached_path(f"hf://SWivid/{repo_name}/{exp_name}/model_{ckpt_step}.pt"))
            ckpt_file = f"ckpts/{exp_name}/model_{ckpt_step}.pt"  # .pt | .safetensors; local path

elif model == "F5TTS_Small":
    model_cls = DiT
    model_cfg = dict(dim=768, depth=18, heads=12, ff_mult=2, text_dim=512, conv_layers=4)
    if ckpt_file == "":
        if args.vocoder_name == "vocos":
            repo_name = model
            exp_name = model
            ckpt_step = 500000
            #ckpt_file = str(cached_path(f"hf://SWivid/{repo_name}/{exp_name}/model_{ckpt_step}.safetensors"))
            ckpt_file = f"ckpts/{exp_name}/model_{ckpt_step}.pt"  # .pt | .safetensors; local path

        elif args.vocoder_name == "bigvgan":
            repo_name = model
            exp_name = model + "_bigvgan"
            ckpt_step = 1250000
            #ckpt_file = str(cached_path(f"hf://SWivid/{repo_name}/{exp_name}/model_{ckpt_step}.pt"))
            ckpt_file = f"ckpts/{exp_name}/model_{ckpt_step}.pt"  # .pt | .safetensors; local path

elif model == "F5TTS_Tiny":
    model_cls = DiT
    model_cfg = dict(dim=512, depth=12, heads=8, ff_mult=2, text_dim=512, conv_layers=4)
    if ckpt_file == "":
        if args.vocoder_name == "vocos":
            repo_name = model
            exp_name = model
            ckpt_step = 800000
            #ckpt_file = str(cached_path(f"hf://SWivid/{repo_name}/{exp_name}/model_{ckpt_step}.safetensors"))
            ckpt_file = f"ckpts/{exp_name}/model_{ckpt_step}.pt"  # .pt | .safetensors; local path
        elif args.vocoder_name == "bigvgan":
            repo_name = "F5-TTS"
            exp_name = "F5TTS_Base_bigvgan"
            ckpt_step = 1250000
            #ckpt_file = str(cached_path(f"hf://SWivid/{repo_name}/{exp_name}/model_{ckpt_step}.pt"))
            ckpt_file = f"ckpts/{exp_name}/model_{ckpt_step}.pt"  # .pt | .safetensors; local path

elif model == "E2-TTS":
    model_cls = UNetT
    model_cfg = dict(dim=1024, depth=24, heads=16, ff_mult=4)
    if ckpt_file == "":
        repo_name = "E2-TTS"
        exp_name = "E2TTS_Base"
        ckpt_step = 1200000
        # ckpt_file = str(cached_path(f"hf://SWivid/{repo_name}/{exp_name}/model_{ckpt_step}.safetensors"))
        ckpt_file = f"ckpts/{exp_name}/model_{ckpt_step}.pt"  # .pt | .safetensors; local path
    elif args.vocoder_name == "bigvgan":  # TODO: need to test
        repo_name = "F5-TTS"
        exp_name = "F5TTS_Base_bigvgan"
        ckpt_step = 1250000
        #ckpt_file = str(cached_path(f"hf://SWivid/{repo_name}/{exp_name}/model_{ckpt_step}.pt"))
        ckpt_file = f"ckpts/{exp_name}/model_{ckpt_step}.pt"  # .pt | .safetensors; local path


print(f"Using {model}...")
ema_model = load_model(model_cls, model_cfg, ckpt_file, mel_spec_type=args.vocoder_name, vocab_file=vocab_file)


import contextlib
import wave
def get_duration_wav(file_path):
    """
    :param file_path:
    :return:
    """
    with contextlib.closing(wave.open(file_path, 'r')) as f:
        frames = f.getnframes()
        rate = f.getframerate()
        duration = frames / float(rate)
    return duration

def main_process(ref_audio, ref_text, text_gen, audio_gen, model_obj, mel_spec_type, remove_silence, speed):
    T1 = time.time()
    wave_path = audio_gen
    main_voice = {"ref_audio": ref_audio, "ref_text": ref_text}
    if "voices" not in config:
        voices = {"main": main_voice}
    else:
        voices = config["voices"]
        voices["main"] = main_voice
    # print("voices: ", voices)
    # pdb.set_trace()
    # for voice in voices:
    #    voices[voice]["ref_audio"], voices[voice]["ref_text"] = preprocess_ref_audio_text(
    #        voices[voice]["ref_audio"], voices[voice]["ref_text"]
    #    )
    #    # print("Voice:", voice)
    #    # print("Ref_audio:", voices[voice]["ref_audio"])
    #    # print("Ref_text:", voices[voice]["ref_text"])

    T2 = time.time()

    generated_audio_segments = []
    reg1 = r"(?=\[\w+\])"
    chunks = re.split(reg1, text_gen)
    reg2 = r"\[(\w+)\]"
    for text in chunks:
        if not text.strip():
            continue
        match = re.match(reg2, text)
        if match:
            voice = match[1]
        else:
            print("No voice tag found, using main.")
            voice = "main"
        if voice not in voices:
            print(f"Voice {voice} not found, using main.")
            voice = "main"
        text = re.sub(reg2, "", text)
        gen_text = text.strip()
        ref_audio = voices[voice]["ref_audio"]
        ref_text = voices[voice]["ref_text"]
        # print(f"Voice: {voice}")

        audio, final_sample_rate, spectragram = infer_process(
            ref_audio, ref_text, gen_text, model_obj, vocoder, mel_spec_type=mel_spec_type, speed=speed,
            nfe_step=nfe_step, cfg_strength=cfg_strength, sway_sampling_coef=sway_sampling_coef, fix_duration=fix_duration
        )
        generated_audio_segments.append(audio)
    T3 = time.time()

    if generated_audio_segments:
        final_wave = np.concatenate(generated_audio_segments)
        with open(wave_path, "wb") as f:
            sf.write(f.name, final_wave, final_sample_rate)
            # Remove silence
            if remove_silence:
                remove_silence_for_generated_wav(f.name)
            # print(f.name)
    T4 = time.time()
    print("preprocess_ref_audio_text: ", T2-T1, " infer_process: ", T3-T2, " postprocess: ", T4-T3)
    
    return T2-T1, T3-T2, T4-T3, get_duration_wav(ref_audio), get_duration_wav(wave_path)


def main():

    infer_dir = output_dir
    os.makedirs(infer_dir, exist_ok=True)

    time_cost = []
    for index, line in enumerate(open(metalst, mode="r", encoding="utf-8")):
        line = line.split("\n")[0].split("|")
        prompt_text = ""
        infer_wav = ""
        if len(line) == 5:
            utt, prompt_text, prompt_wav, infer_text, infer_wav = line
        elif len(line) == 4:
            utt, prompt_text, prompt_wav, infer_text = line
        elif len(line) == 3:
            utt, infer_text, prompt_wav = line
        else:
            print("invalid format")

        #if not os.path.isabs(prompt_wav):
        #    prompt_wav = os.path.join(os.path.dirname(metalst), prompt_wav)

        if infer_wav == "":
            infer_wav = os.path.join(infer_dir, utt+".wav")

        #if not os.path.isabs(infer_wav):
        #    infer_wav = os.path.join(os.path.dirname(metalst), infer_wav)
        #print(prompt_wav, prompt_text, infer_wav, infer_text)

        times = main_process(prompt_wav, prompt_text, infer_text, infer_wav, ema_model, mel_spec_type, remove_silence, speed)
        time_cost.append(times)
    time_cost = np.array(time_cost)
    print(time_cost)
    print("average time_cost:", np.mean(time_cost[1:], axis=0))


if __name__ == "__main__":
    main()
