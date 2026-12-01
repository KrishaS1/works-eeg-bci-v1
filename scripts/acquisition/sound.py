"""Short tones so a cue can be followed with the eyes closed.

winsound.Beep opens the sound device for every tone. On a laptop whose audio
sleeps between sounds that adds about half a second to a second. The player
therefore keeps one sounddevice stream open, writing silence between tones,
so the device never sleeps and a tone starts within one buffer of the call.
The call itself only queues samples, so the cue callback and the marker it
inserts never wait for the speaker. Without sounddevice it falls back to
winsound on a thread. A failed or missing speaker is skipped.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from scripts.common.config import load_sounds

GAP_S = 0.08
RATE = 44100
AMPLITUDE = 0.3
FADE_S = 0.005


def render(steps: list[tuple[int, int]], rate: int = RATE) -> np.ndarray:
    """Sine steps with short fades, separated by GAP_S of silence."""
    parts = []
    fade = int(FADE_S * rate)
    for index, (freq, ms) in enumerate(steps):
        if index:
            parts.append(np.zeros(int(GAP_S * rate), dtype=np.float32))
        n = int(rate * ms / 1000)
        wave = AMPLITUDE * np.sin(2 * np.pi * freq * np.arange(n) / rate)
        ramp = np.minimum(1.0, np.minimum(np.arange(n), np.arange(n)[::-1]) / max(fade, 1))
        parts.append((wave * ramp).astype(np.float32))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


class _OpenStream:
    """One output stream for the whole run. The callback mixes queued tones into silence."""

    def __init__(self):
        import sounddevice

        self.lock = threading.Lock()
        self.pending: np.ndarray = np.zeros(0, dtype=np.float32)
        self.stream = sounddevice.OutputStream(
            samplerate=RATE, channels=1, dtype="float32", latency="low", callback=self._callback
        )
        self.stream.start()

    def _callback(self, out, frames, _time, _status) -> None:
        out.fill(0)
        with self.lock:
            take = min(frames, self.pending.shape[0])
            if take:
                out[:take, 0] = self.pending[:take]
                self.pending = self.pending[take:]

    def play(self, samples: np.ndarray) -> None:
        with self.lock:
            # A new tone replaces whatever is still playing, so it is never queued behind it.
            self.pending = samples

    @property
    def latency_s(self) -> float:
        return float(self.stream.latency)

    def close(self) -> None:
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass


class TonePlayer:
    def __init__(self, experiment_cfg: dict | None = None):
        self.enabled, self.tones = load_sounds(experiment_cfg)
        self.rendered = {name: render(steps) for name, steps in self.tones.items()}
        self.stream = None
        if self.enabled:
            try:
                self.stream = _OpenStream()
            except Exception:
                self.stream = None

    @property
    def backend(self) -> str:
        if not self.enabled:
            return "off"
        return "sounddevice" if self.stream is not None else "winsound"

    def __call__(self, name: str | None) -> None:
        if not self.enabled or not name or name not in self.tones:
            return
        if self.stream is not None:
            self.stream.play(self.rendered[name])
            return
        threading.Thread(target=_beep_steps, args=(self.tones[name],), daemon=True).start()

    def close(self) -> None:
        if self.stream is not None:
            self.stream.close()
            self.stream = None


def _beep_steps(steps: list[tuple[int, int]]) -> None:
    try:
        import winsound
    except ImportError:
        return
    for index, (freq, ms) in enumerate(steps):
        if index:
            time.sleep(GAP_S)
        try:
            winsound.Beep(freq, ms)
        except RuntimeError:
            return
