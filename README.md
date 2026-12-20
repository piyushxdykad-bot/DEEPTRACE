# DeepTrace – AI Deepfake & AI Video Detector

**Is it real, or made by AI?** DeepTrace checks photos, videos and a live camera feed for AI-generated faces and AI-generated video. It runs entirely in the browser: nothing is ever uploaded.

Class 12 · CBSE Artificial Intelligence (843) project.

## Features

- **Three modes:** Photo, Video (16 frames) and Live camera.
- **Automatic face finding:** every face is boxed and scored.
- **Two AI engines:**
  - **Face engine:** is this face real or AI-made?
  - **Scene engine:** is this video frame from a real camera or an AI video generator? It works even when there is no face.
- **Explainable:** heatmaps show the areas that swayed the AI most, and a timeline shows both engines frame by frame.
- **Download report:** saves a report card image of any check.
- **Honest answers:** *Likely real* (30% or less), *Not sure* (31–69%) or *Likely AI-generated* (70%+). It is a warning sign, never proof.

## Results (on data never seen in training)

| Test | Result |
| --- | --- |
| Faces, overall (2,000 faces) | 88.7% correct |
| StyleGAN faces caught | 97.2% |
| Stable Diffusion XL faces caught | 98.7% |
| Google Veo 3 videos caught | 93.6% |
| OpenAI Sora 2 videos caught | 91.4% |
| Ordinary real videos judged real | 93.1% |

### Known limits

- 17.8% of real HD videos and 12.2% of real portrait photos still score 70% or more.
- A brand-new generator, heavy filters or very low quality can fool it.
- It checks images and video frames only, not voices.

## Run it

- **Online:** drag this folder onto [Netlify Drop](https://app.netlify.com/drop), or turn on **GitHub Pages** for this repository (Settings → Pages → branch `main`, folder `/`). Live camera needs an https link.
- **Locally:** run `python3 -m http.server 8000` in this folder, then open http://localhost:8000. Opening `index.html` directly will not work, because the models need a web server.

## How it was built

Both engines are MobileNet networks retrained with transfer learning in TensorFlow/Keras, then converted to TensorFlow.js (6.2 MB each). The training, evaluation and conversion scripts are in [`training/`](training).

| Engine | Versions | Key lesson |
| --- | --- | --- |
| Face | A → B → C → D | Model A caught only 7.8% of Stable Diffusion faces. Model C flagged half the real faces inside videos, which was fixed in D with 579 faces cut from videos. |
| Scene | v1 → v2 → v3 | v1 caught 57% of Sora 2 videos and called 42.6% of real HD videos AI-made ("sharp means AI"). v3 added Veo 3 / Sora 2 videos and 791 real HD videos. |

The scripts use the absolute paths of the machine they were run on; change the paths at the top of each script to reproduce the results.

## Project structure

```
index.html            the app
model/detector/       tiny face detector
model/face/           face engine D (TensorFlow.js)
model/scene/          scene engine v3 (TensorFlow.js)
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
