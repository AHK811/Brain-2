from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SpeechOutput:
    waveform: np.ndarray
    sample_rate: int
    language: str


class KokoroSpeechOutput:
    """Optional English TTS renderer; separate from Brain-2's learned Thinker."""

    def __init__(self, *, lang_code: str = "a", voice: str | None = None, pipeline=None) -> None:
        if lang_code not in {"a", "b"}:
            raise ValueError("initial Kokoro integration supports American or British English only")
        if voice is None:
            voice = "af_bella" if lang_code == "a" else "bf_emma"
        if not voice:
            raise ValueError("voice must be non-empty")
        if pipeline is None:
            try:
                from kokoro import KPipeline
            except ImportError as exc:
                raise RuntimeError(
                    "Kokoro voice output requires the optional dependency; "
                    "install pip install -e .[voice]"
                ) from exc
            pipeline = KPipeline(lang_code=lang_code)
        self.pipeline = pipeline
        self.lang_code = lang_code
        self.voice = voice

    def synthesize(self, text: str, *, speed: float = 1.0) -> SpeechOutput:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("TTS text must be non-empty")
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError("speed must be finite and positive")
        chunks = []
        for _, _, audio in self.pipeline(
            text,
            voice=self.voice,
            speed=float(speed),
            split_pattern=r"\n+",
        ):
            chunk = np.asarray(audio, dtype=np.float32).reshape(-1)
            if chunk.size and np.isfinite(chunk).all():
                chunks.append(chunk)
        if not chunks:
            raise RuntimeError("Kokoro did not produce any audio chunks")
        return SpeechOutput(
            waveform=np.concatenate(chunks),
            sample_rate=24000,
            language="en",
        )

    @staticmethod
    def write_wav(output: SpeechOutput, path: Path) -> Path:
        try:
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError(
                "writing WAV files requires soundfile; install pip install -e .[voice]"
            ) from exc
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(destination), output.waveform, output.sample_rate)
        return destination


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="brainlab-tts")
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lang-code", choices=("a", "b"), default="a")
    parser.add_argument("--voice", default=None)
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args(argv)
    backend = KokoroSpeechOutput(lang_code=args.lang_code, voice=args.voice)
    output = backend.synthesize(args.text, speed=args.speed)
    destination = backend.write_wav(output, args.out)
    print(str(destination))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
