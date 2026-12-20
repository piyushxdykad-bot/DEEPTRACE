# DeepTrace – AI Deepfake & AI Video Detector

**Is it real, or made by AI?** DeepTrace checks photos, videos and a live camera feed for AI-generated faces and AI-generated video. It runs entirely in the browser: nothing is ever uploaded.

Class 12 · CBSE Artificial Intelligence (843) project.

## Features

- **Three modes:** Photo, Video (16 frames) and Live camera.
- **Automatic face finding:** every face is boxed and scored.
- **Two AI engines:**
  - **Face engine:** is this face real or AI-made?
  - **Scene engine:** is this video frame from a real camera or an AI video generator? It works even when there is no face. Two versions (v3 and v5) vote together as an ensemble.
- **Explainable:** heatmaps show the areas that swayed the AI most, and a timeline shows both engines frame by frame.
- **Download report:** saves a report card image of any check.
- **Honest answers:** *Likely real* (30% or less), *Not sure* (31–69%) or *Likely AI-generated* (70%+). It is a warning sign, never proof.

## Results (on data never seen in training)

| Test | Result |
| --- | --- |
| Faces, overall (2,000 faces) | 91.5% correct |
| Real portrait photos wrongly flagged | 6.4% |
| StyleGAN faces caught | 94.6% |
| Stable Diffusion XL faces caught | 99.4% |
| Google Veo 3 videos caught | 90.4% |
| OpenAI Sora 2 videos caught | 88.7% |
| Ordinary real videos judged real | 95.5% |

### Known limits

- 12.4% of real HD videos and 6.4% of real portrait photos still score 70% or more.
- A brand-new generator, heavy filters or very low quality can fool it.
- It checks images and video frames only, not voices.

## Run it

- **Online:** drag this folder onto [Netlify Drop](https://app.netlify.com/drop), or turn on **GitHub Pages** for this repository (Settings → Pages → branch `main`, folder `/`). Live camera needs an https link.
- **Locally:** run `python3 -m http.server 8000` in this folder, then open http://localhost:8000. Opening `index.html` directly will not work, because the models need a web server.

## How it was built

All engines are MobileNet networks retrained with transfer learning in TensorFlow/Keras on 41,669 face images, 1,637 faces cut from videos and 9,918 videos, then converted to TensorFlow.js (6.2 MB each). The training, evaluation and conversion scripts are in [`training/`](training).

| Engine | Versions | Key lesson |
| --- | --- | --- |
| Face | A → B → C → D → E | Model A caught only 7.8% of Stable Diffusion faces. Model C flagged half the real faces inside videos (fixed in D and E with faces cut from videos). E doubled the training data and halved false alarms on real photos. |
| Scene | v1 → v5, ensemble v3 + v5 | v1 caught 57% of Sora 2 videos and called 42.6% of real HD videos AI-made ("sharp means AI"). v4 added 1,946 real HD videos and swung the other way (55% of Sora 2 caught). v5 rebalanced, and averaging v3 and v5 gave the best trade-off. |

The scripts use the absolute paths of the machine they were run on; change the paths at the top of each script to reproduce the results.

## Project structure

```
index.html            the app
model/detector/       tiny face detector
model/face/           face engine E (TensorFlow.js)
model/scene/          scene engine v3 (TensorFlow.js)
model/scene2/         scene engine v5 (TensorFlow.js), averaged with v3
samples/              6 unlabelled sample photos and 4 sample videos
lib/face-api.js       face-api with TensorFlow.js built in
sw.js                 offline support
training/             Python training and evaluation code, final Keras models, results
```

## Data and credits

- **Faces:** [140k Real and Fake Faces](https://huggingface.co/datasets/RajuFace/140k-Real-and-Fake-Faces) (FFHQ by NVIDIA + StyleGAN fakes) and [BitMind FFHQ Stable Diffusion XL faces](https://huggingface.co/datasets/bitmind/ffhq-256___stable-diffusion-xl-base-1.0_training_faces).
- **Videos:** [GenVideo-50k](https://huggingface.co/datasets/sshaiton/GenVideo-50k-shard) (MIT), [OpenVid-1M](https://huggingface.co/datasets/Dev-Jahn/OpenVid-1M-wds) (CC BY 4.0), and the [Veo 3](https://huggingface.co/datasets/34data/gen-videos-veo3) and [Sora 2](https://huggingface.co/datasets/34data/gen-videos-sora2) collections by 34data.
- **Sample videos:** `video_1` and `video_3` are real clips from OpenVid-1M (CC BY 4.0). `video_2` (Veo 3) and `video_4` (Sora 2) are AI-generated. All four come from held-out test sets.
- **Face detection:** [face-api](https://github.com/vladmandic/face-api) by Vladimir Mandic (MIT).
- **Base network:** MobileNet (Howard et al., 2017).
- **Heatmaps:** occlusion method (Zeiler & Fergus, 2014).
- Built with help from Claude (Anthropic).
