import laion_clap
import numpy as np
import torch
import librosa
import os
import contextlib
#from pydub import AudioSegment

TEMPERATURE = 20

with open(os.devnull, "w") as devnull:
    with contextlib.redirect_stdout(devnull):
        model = laion_clap.CLAP_Module(enable_fusion=False, amodel= 'HTSAT-base')
        model.load_ckpt("checkpoints/music_audioset_epoch_15_esc_90.14.pt") #pretrained checkpoint

#zero-shot scoring

prompts = {
    "energy": {
        "low": "A slow, mellow and low-energy song.",
        "high": "An energetic, stimulating and fast-paced song."
    },
    "happiness": {
        "low": "A sad and melancholic song.",
        "high": "A happy and cheerful song."
    },
    "warmth": {
        "low": "A cold and distant song.",
        "high": "A warm and comforting song."
    }
}

text_embeds = {}

with torch.no_grad():
    for cat in prompts:
        text_embeds[cat] = model.get_text_embedding([prompts[cat]["low"], prompts[cat]["high"]], use_tensor=True)

        # Normalize
        text_embeds[cat] = torch.nn.functional.normalize(text_embeds[cat], dim=-1)


#prompts_embed = [energy_embed, happy_embed, warm_embed]

def song_to_vector(audio_path, prompt_embeds=None):

    if prompt_embeds is None: 
        prompt_embeds = text_embeds

    #chunk song into 10 sec segments 
    song, srate = librosa.load(audio_path, sr=48000, mono=True)
    chunk_size = 10 * srate  # 10 seconds

    chunks = []

    for start in range(0, len(song), chunk_size):
        segment = song[start:start + chunk_size]

        if len(segment) < chunk_size:
            padding = chunk_size - len(segment)
            segment = np.pad(segment, (0, padding)) #pad with silence if needed

        chunks.append(segment)

    all_sims = {cat: [] for cat in prompt_embeds}

    with torch.no_grad():

        for chunk in chunks:
            audio_tensor = torch.tensor(chunk, dtype=torch.float32)
            audio_embeds = model.get_audio_embedding_from_data(x=[audio_tensor], use_tensor=True)
            audio_embeds = torch.nn.functional.normalize(audio_embeds, dim=-1)

            for cat in prompt_embeds:
                similarities = audio_embeds @ prompt_embeds[cat].T
                all_sims[cat].append(similarities.mean(dim=0))

        vibe_vector = {}

        for cat in prompt_embeds:
            avg_similarities = torch.stack(all_sims[cat]).mean(dim=0)

            # Similarity to low and high prompts
            low_sim = avg_similarities[0]
            high_sim = avg_similarities[1]

            probabilities = torch.softmax(torch.stack([low_sim, high_sim])*TEMPERATURE, dim=0)

            vibe_vector[cat] = probabilities[1].item()

    return vibe_vector

if __name__ == "__main__":
  import sys

  if len(sys.argv) > 1:
      path = sys.argv[1]
  else:
      path = input("Enter song file path: ")

  if not path:
      print("No song selected.")
  else:
      result = song_to_vector(path)

      print(f"\n{path}")
      for cat, score in result.items():
          print(f"  {cat:8} {score:.2f}")