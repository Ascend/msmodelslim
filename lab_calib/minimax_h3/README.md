# MiniMax-H3 calibration sample

This directory contains one four-file calibration set for each MiniMax-H3 task family. The prompt is embedded in `index.jsonl`.

## FL2VA

- `fl2va_image.png`: official keyframe image from `reproducible-768p-fl2va-request.sh`.
- `fl2va.mp4`: official generated result from `assets/fl2va.mp4`.
- `fl2va_audio.wav`: mono 16 kHz PCM audio extracted from `fl2va.mp4`.
- Prompt: the complete official prompt from `reproducible-768p-fl2va-request.sh`.

## Ref2VA

- `ref2va_reference.mp4`: official reference video from `full-2k-ref2va-h3-base.sh`.
- `ref2va_voice_reference.mp3`: official reference audio from `full-2k-ref2va-h3-base.sh`.
- `ref2va_reference_frame.jpg`: first frame extracted from the official reference video.
- Prompt: the complete official expanded prompt from the Hugging Face model card.

The MiniMax-H3 open-weight license has territory and use restrictions. Review the model card and license documentation before redistribution or commercial use.
