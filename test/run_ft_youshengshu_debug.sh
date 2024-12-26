set -exo
current_dir=$(pwd)
cd ${current_dir}
#source ${current_dir}/.bashrc2
#conda activate f5tts
#export PYTHONPATH=$current_dir/src:$PYTHONPATH
export LD_LIBRARY_PATH=/apdcephfs_qy3/share_301069248/users/yougenyuan/backup/miniconda3/envs/f5tts/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH

stage=0
stop_stage=0

if [ ${stage} -le -1 ] && [ ${stop_stage} -ge -1 ]; then
    echo "start stage ${stage}, stop stage ${stop_stage}"
    # Prepare the youshengshu_20k dataset
    data=./datasets
    for x in youshengshu_20k_debug_pinyin; do
        python3 src/f5_tts/train/datasets/prepare_csv_mels_mp.py ${data}/${x} ${data}/${x} --num_thread 128
    done
fi

if [ ${stage} -le 0 ] && [ ${stop_stage} -ge 0 ]; then
    for x in youshengshu_20k_debug; do
        fp16=""
        exp_name="F5TTS_Base" #choices=["F5TTS_Base", "E2TTS_Base"]
        learning_rate=1e-5
        batch_size_per_gpu=16000
        batch_size_type=frame #choices=["frame", "sample"]
        max_samples=64
        grad_accumulation_steps=1
        max_grad_norm=1.0
        epochs=100
        num_warmup_updates=2000
        save_per_updates=5000
        last_per_steps=5000
        num_workers=2
        dataset_type="CustomDataset"  # CustomDataset or CustomDatasetPath
        audio_type="mel"  # mel or raw
        dataset_name=${x}
        tokenizer=pinyin #choices=["pinyin", "char", "custom"]
        accelerate launch --num_processes 8 ${fp16} src/f5_tts/train/finetune_cli.py --exp_name ${exp_name} \
            --learning_rate ${learning_rate} --batch_size_per_gpu ${batch_size_per_gpu} --batch_size_type ${batch_size_type} \
            --max_samples ${max_samples} --grad_accumulation_steps ${grad_accumulation_steps} --max_grad_norm ${max_grad_norm} \
            --epochs ${epochs} --num_warmup_updates ${num_warmup_updates} --save_per_updates ${save_per_updates} \
            --last_per_steps ${last_per_steps} --dataset_name ${dataset_name} --tokenizer ${tokenizer} \
            --num_workers ${num_workers} --dataset_type ${dataset_type} --audio_type ${audio_type}
    done
fi

if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
    n=youshengshu_20k
    for t in pangbai-male; do
        for c in 10000 20000 30000 40000; do
            accelerate launch src/f5_tts/eval/eval_infer_batch_pangbai.py  -s 0 -n $n -c $c -t ${t} -nfe 16
        done
    done
fi

if [ ${stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
    lang=zh
    for c in 10000 20000 30000 40000; do
    # for c in 300000; do
        for eval_task in wer secs; do
            model_name=youshengshu_20k
            task_name=pangbai-male
            nfe=euler_nfe16_ss-1
            gen_wav_dir=results/${model_name}_${c}/${task_name}/seed0_${nfe}_cfg2.0_speed1.0
            python3 src/f5_tts/eval/eval_pangbai-male.py $eval_task $lang $gen_wav_dir
        done
    done
fi

if [ ${stage} -le 3 ] && [ ${stop_stage} -ge 3 ]; then
    for lang in zh; do
        for eval_task in wer secs; do
            model_name=F5TTS_Base
            task_name=pangbai-male #seedtts_test_${lang}
            nfe=euler_nfe16_ss-1
            gen_wav_dir=results/${model_name}_1200000/${task_name}/seed0_${nfe}_cfg2.0_speed1.0
            python3 src/f5_tts/eval/eval_pangbai-male.py $eval_task $lang $gen_wav_dir
        done
    done
fi

if [ ${stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
    for lang in zh; do
        for eval_task in secs; do
            model_name=E2TTS_Base
            task_name=seedtts_test_${lang}
            nfe=midpoint_nfe32
            gen_wav_dir=results/${model_name}_1200000/${task_name}/seed0_${nfe}_cfg2.0_speed1.0
            python3 src/f5_tts/eval/eval_seedtts_testset.py $eval_task $lang $gen_wav_dir
        done
    done
fi

echo "success on `date`"
exit 0
