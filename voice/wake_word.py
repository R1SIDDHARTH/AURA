#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────────
#  arca/wake_word.py
#
#  Local, offline wake-word detection via openWakeWord. Keeps the mic open at
#  low CPU cost while Aura is idle, and returns control to the caller the
#  instant the configured keyword is heard. No camera, no cloud calls, no API
#  cost — this is the only thing running while nobody's talking to Aura.
#
#  Uses a stock openWakeWord pretrained keyword (config.WAKE_WORD_MODEL,
#  default "hey_jarvis") as a stand-in trigger phrase. openWakeWord doesn't
#  ship a pretrained "Aura" model; swap in a custom-trained one later by
#  pointing WAKE_WORD_MODEL at its name (see openWakeWord's training docs).
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import logging
import os
import sys

import numpy as np
import pyaudio

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import config

log = logging.getLogger("arca.wake_word")

_RATE = 16000
_FRAME_SAMPLES = 1280  # 80ms @ 16kHz — openWakeWord's native frame size


class WakeWordListener:
    """
    Blocks on `wait_for_wake_word()` until the configured wake word is heard.
    Opens/closes the mic stream per call so the conversation loop can take
    exclusive ownership of the mic afterwards.
    """

    def __init__(self):
        from openwakeword.model import Model
        from openwakeword.utils import download_models

        # No-op after the first run — models are cached under openwakeword's
        # install directory once downloaded.
        download_models([config.WAKE_WORD_MODEL])
        self._model = Model(wakeword_models=[config.WAKE_WORD_MODEL])
        self._pa = pyaudio.PyAudio()

    def wait_for_wake_word(self) -> None:
        """Block until the configured wake word is detected, then return."""
        stream = self._pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=_RATE,
            input=True,
            input_device_index=config.MIC_DEVICE_INDEX,
            frames_per_buffer=_FRAME_SAMPLES,
        )
        log.info(f"Listening for wake word '{config.WAKE_WORD_MODEL}'...")
        try:
            while True:
                data = stream.read(_FRAME_SAMPLES, exception_on_overflow=False)
                audio = np.frombuffer(data, dtype=np.int16)
                scores = self._model.predict(audio)
                if scores.get(config.WAKE_WORD_MODEL, 0.0) >= config.WAKE_WORD_THRESHOLD:
                    log.info("Wake word detected.")
                    self._model.reset()
                    return
        finally:
            stream.stop_stream()
            stream.close()

    def close(self) -> None:
        self._pa.terminate()
