# transcriber

A self-hosted **speech-to-text API** with optional speaker diarization. It runs [WhisperX](https://github.com/m-bain/whisperX) on a GPU and returns time-aligned segments as JSON.

Built with FastAPI. Packaged as a Docker container with NVIDIA GPU support.

---

## Features

- **Transcription** with the Whisper `large-v3-turbo` model
- **Word-level alignment** of the text with the audio
- **Speaker diarization** on request, with `pyannote/speaker-diarization-3.1`
- **Audio and video input**: MP3, WAV, FLAC, OGG, WebM, MP4, MOV, MKV and AVI. The audio track of a video is extracted with ffmpeg
- **Language**: Russian by default, any Whisper language code, or `auto` for detection
- Up to 3 transcriptions run at the same time; further requests wait for a free slot
- Files up to 3 GB

---

## Requirements

- Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) and an NVIDIA GPU
- A [Hugging Face token](https://huggingface.co/settings/tokens). The diarization models are gated: accept the conditions of [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) and [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) on their pages first

---

## Quick Start

**1. Clone the repository:**

```bash
git clone https://github.com/GoodchildTrevor/transcriber.git
cd transcriber
```

**2. Set the Hugging Face token.** Docker Compose reads `HF_TOKEN` from the environment or from a `.env` file next to `docker-compose.yml`. The `.env` file is in `.gitignore`.

```bash
HF_TOKEN=hf_your_token
```

**3. Build and start:**

```bash
docker compose up -d --build
```

The first start downloads the models into `./hf_host`, which is mounted as the Hugging Face cache. The API then listens on `http://localhost:8005`, with interactive docs at `/docs`.

---

## API

### `POST /transcriber`

Upload a file as the multipart field `file`. The options are query parameters.

| Parameter | Default | Description |
|---|---|---|
| `language` | `ru` | Language code, or `auto` to detect the language |
| `diarization` | `false` | Label each segment and word with a speaker |
| `num_participants` | not set | Largest expected number of speakers, from 1 to 100. Used only with diarization. When it is not set, the number of speakers is detected |

**Example:**

```bash
curl -X POST "http://localhost:8005/transcriber?language=ru&diarization=true&num_participants=2" \
  -F "file=@meeting.mp3"
```

**Response:**

```json
{
  "segments": [
    {
      "start": 0.52,
      "end": 3.18,
      "text": "Добрый день, начинаем.",
      "speaker": "SPEAKER_00",
      "words": [
        {"word": "Добрый", "start": 0.52, "end": 0.91, "score": 0.93, "speaker": "SPEAKER_00"}
      ]
    }
  ]
}
```

The values above are an illustration. The `speaker` fields are present only when `diarization=true`.

**Errors:**

| Status | Reason |
|---|---|
| `400` | The file type is not supported |
| `413` | The file is larger than the limit |
| `500` | Decoding, transcription, alignment or diarization failed |

---

## Configuration

The settings are constants in `app/config.py`.

| Constant | Default | Meaning |
|---|---|---|
| `MODEL_NAME` | `large-v3-turbo` | Whisper model |
| `COMPUTE_TYPE` | `float32` | Compute type of the model |
| `BATCH_SIZE` | `16` | Batch size for transcription |
| `LANGUAGE` | `ru` | Default language; its alignment model is loaded at startup |
| `MAX_CONCURRENT_TRANSCRIPTIONS` | `3` | Requests processed at the same time |
| `MAX_FILE_SIZE` | 3 GB | Upload size limit |
| `ALLOWED_AUDIO_TYPES`, `ALLOWED_VIDEO_TYPES` | see the file | Accepted MIME types |

Environment variables:

| Variable | Meaning |
|---|---|
| `HF_TOKEN` | Hugging Face token for the gated diarization models |
| `HF_HOME` | Hugging Face cache folder inside the container (default `/root/.cache/huggingface`) |

---

## Project Structure

```
transcriber/
├── app/
│   ├── main.py          # FastAPI app, model loading, the /transcriber endpoint
│   ├── utils.py         # Audio decoding, transcription, alignment, diarization
│   ├── models.py        # Upload validation and request parameters
│   └── config.py        # Constants
├── Dockerfile
├── docker-compose.yml
├── entrypoint.sh        # cuDNN path, Hugging Face login, GPU diagnostics
└── requirements.txt
```

Logs go to stdout and `transcriber.log`.

---

## Related Projects

- [owui-tools](https://github.com/GoodchildTrevor/owui-tools) — its `transcriber.py` is an Open WebUI pipe that sends chat attachments to this service.

---

## License

The code is licensed under the [Apache License 2.0](LICENSE). The Whisper and pyannote models are subject to their own licenses.
