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
    # Prepare the Emilia dataset
    # python3 src/f5_tts/train/datasets/prepare_emilia.py
    data=./datasets
    for x in Emilia_ZH_EN_debug_pinyin; do
        python3 test/local/prepare_emilia_by_metadata.py
    done
fi

if [ ${stage} -le 0 ] && [ ${stop_stage} -ge 0 ]; then
    for x in Emilia_ZH_EN_debug; do
        fp16=""
        accelerate launch --num_processes 8 ${fp16} src/f5_tts/train/train_tiny_v100.py
    done
fi

if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
    n=Emilia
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
            model_name=Emilia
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
