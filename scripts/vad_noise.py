import contextlib
import os
import numpy as np
import torch

SR = 16000


@contextlib.contextmanager
def _trusted_torch_load():
    """Temporarily allow full checkpoint loading for official pyannote checkpoints."""
    orig = torch.load

    def patched(*a, **k):
        if k.get("weights_only") is None:
            k["weights_only"] = False
        return orig(*a, **k)

    torch.load = patched

    try:
        yield
    finally:
        torch.load = orig


def build_vad(kind="pretrained", device=None):
    """Build a pyannote VAD."""

    from pyannote.audio import Pipeline, Model
    from pyannote.audio.pipelines import VoiceActivityDetection

    token = os.environ.get("HF_TOKEN", True)

    with _trusted_torch_load():

        if kind == "pretrained":
            pipe = Pipeline.from_pretrained(
                "pyannote/voice-activity-detection",
                use_auth_token=token
            )

        elif kind == "seg3":
            model = Model.from_pretrained(
                "pyannote/segmentation-3.0",
                use_auth_token=token
            )

            pipe = VoiceActivityDetection(
                segmentation=model
            )

            pipe.instantiate({
                "min_duration_on": 0.0,
                "min_duration_off": 0.0
            })

        else:
            raise ValueError(
                "kind must be 'pretrained' or 'seg3'"
            )

    dev = device or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    pipe.to(torch.device(dev))

    return pipe


def speech_regions(wave, pipe):
    wave = np.asarray(wave, dtype=np.float32)

    wav = torch.from_numpy(wave).unsqueeze(0)

    output = pipe({
        "waveform": wav,
        "sample_rate": SR
    })

    return [
        (segment.start, segment.end)
        for segment in output.get_timeline().support()
    ]


def noise_intervals(n_samples, regions):
    duration = n_samples / SR

    segments = []
    t = 0.0

    for start, end in sorted(regions):

        if start > t:
            segments.append((t, start))

        t = max(t, end)

    if t < duration:
        segments.append((t, duration))

    return segments


def extract_noise(wave, pipe):
    wave = np.asarray(wave, dtype=np.float32)

    regions = speech_regions(wave, pipe)

    segments = noise_intervals(
        len(wave),
        regions
    )

    chunks = [
        wave[int(start * SR):int(end * SR)]
        for start, end in segments
    ]

    chunks = [
        chunk for chunk in chunks
        if len(chunk) > 0
    ]

    if chunks:
        noise = np.concatenate(chunks)
    else:
        noise = np.zeros(0, dtype=np.float32)

    info = {
        "n_speech_regions": len(regions),
        "n_noise_segs": len(chunks),
        "noise_ms": 1000 * len(noise) / SR,
        "seg_ms": [
            1000 * len(chunk) / SR
            for chunk in chunks
        ]
    }

    return noise, info
