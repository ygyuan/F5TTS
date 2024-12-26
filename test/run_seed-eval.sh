set -exo
current_dir=$(pwd)
cd ${current_dir}
#source ${current_dir}/.bashrc2
#conda activate f5tts
export PYTHONPATH=$current_dir/src:$current_dir/src/third_party/BigVGAN:$PYTHONPATH
export LD_LIBRARY_PATH=/apdcephfs_qy3/share_301069248/users/yougenyuan/backup/miniconda3/envs/f5tts/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH

stage=2
stop_stage=2

if [ ${stage} -le -1 ] && [ ${stop_stage} -ge -1 ]; then
    echo "start stage ${stage}, stop stage ${stop_stage}"
    for x in pangbai-male_pinyin; do 
        python src/f5_tts/train/datasets/prepare_csv_wavs.py data/${x} data/${x}
    done
fi

if [ ${stage} -le 0 ] && [ ${stop_stage} -ge 0 ]; then
    for x in pangbai-male; do
        fp16=""
        exp_name="F5TTS_Base" #choices=["F5TTS_Base", "E2TTS_Base"]
        learning_rate=1e-5
        batch_size_per_gpu=5000
        batch_size_type=frame #choices=["frame", "sample"]
        max_samples=64
        grad_accumulation_steps=1
        max_grad_norm=1.0
        epochs=100000
        num_warmup_updates=100
        save_per_updates=5000
        last_per_steps=5000
        dataset_name=${x}
        tokenizer=pinyin #choices=["pinyin", "char", "custom"]
        accelerate launch ${fp16} src/f5_tts/train/finetune_cli.py --exp_name ${exp_name} \
            --learning_rate ${learning_rate} --batch_size_per_gpu ${batch_size_per_gpu} --batch_size_type ${batch_size_type} \
            --max_samples ${max_samples} --grad_accumulation_steps ${grad_accumulation_steps} --max_grad_norm ${max_grad_norm} \
            --epochs ${epochs} --num_warmup_updates ${num_warmup_updates} --save_per_updates ${save_per_updates} \
            --last_per_steps ${last_per_steps} --dataset_name ${dataset_name} --tokenizer ${tokenizer}
    done
fi


if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
    n=F5TTS_Base
    m=bigvgan # choices=["bigvgan", "vocos"]
    for t in seedtts_test_zh seedtts_test_en; do
        for c in 1250000; do
            accelerate launch src/f5_tts/eval/eval_infer_batch.py -s 0 -n $n -c $c -m ${m} -t ${t} -nfe 16
        done
    done
fi


if [ ${stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
    c=1250000
    for lang in zh; do
        for eval_task in wer_detail; do
            model_name=F5TTS_Base
            task_name=seedtts_test_${lang}
            is_bigvgan="_bigvgan"
            nfe=euler_nfe16${is_bigvgan}_ss-1
            gen_wav_dir=results/${model_name}_${c}/${task_name}/seed0_${nfe}_cfg2.0_speed1.0
            python3 src/f5_tts/eval/eval_seedtts_testset.py $eval_task $lang $gen_wav_dir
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
