# Hibiki-Zero (`kyutai/hibiki-zero-3b-pytorch-bf16`) — Live Simultaneous Colab Demo

Continuous, real-time simultaneous speech-to-speech and speech-to-text translation demo for **Hibiki-Zero (3B)** designed for rapid hot-reload iteration on **Google Colab GPUs**.

## Project Layout

* `hibiki_demo/engine.py` — Loads `kyutai/hibiki-zero-3b-pytorch-bf16` and `Mimi` once into a persistent `HibikiBundle` (`12.5 Hz`, `80 ms` frames, 16 Mimi codebooks, Hibiki CFG conditioning).
* `hibiki_demo/live_server.py` — Background `aiohttp` WebSocket server exposed via a public `*.gradio.live` HTTPS/WSS tunnel. Reuses the already-loaded GPU `bundle` for continuous full-duplex streaming without reloading the 3B weights.
* `hibiki_demo/live_ui.html` — Single-page Web Audio (`AudioWorklet`) client that continuously captures 24 kHz microphone audio, streams `80 ms` PCM frames to Colab, plays back simultaneous English speech with zero-gap scheduling, and displays live streaming subtitles and step latency.
* `hibiki_demo/ui.py` — Optional Gradio clip-by-clip inspector with 12.5 Hz alignment plot and stereo comparison track.
* `hibiki_zero_colab_demo.ipynb` — Thin Google Colab runner notebook.
