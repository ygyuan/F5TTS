set -exo
current_dir=$(pwd)
cd ${current_dir}
#source ${current_dir}/.bashrc2
#conda activate f5tts
export PYTHONPATH=$current_dir/src_online:$current_dir/src/third_party/BigVGAN:$PYTHONPATH
export LD_LIBRARY_PATH=/apdcephfs_qy3/share_301069248/users/yougenyuan/backup/miniconda3/envs/f5tts/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH

stage=1
stop_stage=1

if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
    t=test_demo4_h10
    nfe_step=16
    c=1200000
    #for t in test_demo4; do
    for nfe_step in 16; do
        for c in 900000; do
            model="F5TTS_Tiny"
            model_name="F5TTS_Tiny_debug" #"WenetSpeech4TTS" #"pangbai-male" #"youshengshu_20k" #"pangbai-male" #"F5TTS_Base" #"youshengshu_20k"
            ckpt_file=ckpts/${model_name}/model_${c}.pt
            metalst=./datasets/meta_${t}.lst
            output_dir=results/${model_name}_${c}_online/${t}_${nfe_step}nfe
            vocoder_name="vocos" #"vocos"  #"bigvgan"
            #[ ! -f $meta ] && grep "f5-tts_infer-cli" test/run_demo_youshengshu.sh | awk '{split($7, a, "/"); split(a[3], b, "."); printf "%03d-%s|%s|%s|%s\n", NR, b[1], $9, $7, $11}' | sed 's/"//g' | sed 's/data/\/apdcephfs_qy3\/share_301069248\/users\/yougenyuan\/software\/github\/F5-TTS\/datasets/g' > $meta 
            CUDA_VISIBLE_DEVICES="0" f5-tts_infer-meta --model ${model} --ckpt_file ${ckpt_file} \
                --metalst ${metalst} --output_dir $output_dir \
                --vocoder_name ${vocoder_name} --nfe_step ${nfe_step}
            exit 0

            wav_list=list_${t}.txt
            #[ ! -f $wav_list ] && \
                find ${output_dir}/ -name "*.wav" | sort -k 1 | awk '{print "file "$1}' > $wav_list
            wav_path=results/${model_name}_${c}/${model_name}_${t}_${nfe_step}.wav
            /usr/bin/ffmpeg -f concat -safe 0 -i $wav_list -af "volume=0dB" -c:a pcm_s16le $wav_path
        done
    done
fi


if [ ${stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
    t=test_demo4
    nfe_step=16
    c=1200000
    #for t in test_demo4; do
    for nfe_step in 16; do        
        for c in 900000; do
            model_name="F5TTS_Tiny_debug" #"WenetSpeech4TTS" #"pangbai-male" #"youshengshu_20k" #"pangbai-male"
            for eval_task in wer_detail secs dnsmos; do
            #for eval_task in wer_detail; do
                lang=zh
                metalst=./datasets/meta_${t}.lst
                gen_wav_dir=results/${model_name}_${c}/${t}_${nfe_step}nfe
                python3 src/f5_tts/eval/eval_test_demo1.py $eval_task $lang $metalst $gen_wav_dir
            done
        done
    done
fi

echo "success on `date`"
exit 0
