import subprocess
import numpy as np
from config import Config


class PcmStream:
    """Streaming float32 PCM reader from an ffmpeg stdout pipe."""

    def __init__(self, url: str, cfg: Config, user_agent: str = ""):
        self.url = url
        self.cfg = cfg
        self.user_agent = user_agent
        self.proc = None

    def close(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2)
        if self.proc.stdout:
            self.proc.stdout.close()
        self.proc = None

    def __iter__(self):
        cmd = ["ffmpeg", "-v", "error"]
        if self.user_agent:
            cmd += ["-user_agent", self.user_agent]
        cmd += [
            "-i", self.url,
            "-f", "f32le", "-acodec", "pcm_f32le",
            "-ac", str(self.cfg.CHANNELS), "-ar", str(self.cfg.SAMPLE_RATE), "pipe:1",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        block = self.cfg.chunk_frames * self.cfg.CHANNELS * 4
        try:
            while True:
                raw = self.proc.stdout.read(block)
                if not raw:
                    break
                if len(raw) < block:
                    raw = raw + b"\x00" * (block - len(raw))
                yield np.frombuffer(raw, dtype="<f4").reshape(
                    self.cfg.chunk_frames, self.cfg.CHANNELS
                ).copy()
        finally:
            self.close()


def iter_pcm_chunks(url: str, cfg: Config, user_agent: str = "") -> PcmStream:
    return PcmStream(url, cfg, user_agent)
