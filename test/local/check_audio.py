import torchaudio
print(torchaudio.list_audio_backends())
torchaudio.set_audio_backend("soundfile")
path = "/nlp_group/tts/emilia/EN/EN-B000247/EN_B00024_S00357_W000085.mp3"
audio, source_sample_rate = torchaudio.load(path)
print(audio.size(), source_sample_rate)
