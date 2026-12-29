from dataclasses import dataclass, field


@dataclass
class Config :
        N_FFT : int = 2048
        HOP_LENGTH : int = 512
        SAMPLE_RATE : int = 44100
        WINDOW : str = "hann"
        CHANNELS : int = 2
        CHUNK_DURATION_MS : int = 100
        PRECISION_STEPS : dict = field(
                default_factory=lambda: {"1.00": 0.01, "1.00001": 0.00001}
        )
        RECIPE_VERSION : str = "1.0"
        WS_HOST : str = "127.0.0.1"
        WS_PORT : int = 8765
        UDP_HOST : str = "127.0.0.1"
        UDP_PORT : int = 9000
        PACKET_DEADLINE_MS : int = 200
        JITTER_BUFFER_MS : int = 120

        def __post_init__(self):
                if self.N_FFT <= 0 or self.HOP_LENGTH <= 0:
                        raise ValueError("N_FFT and HOP_LENGTH must be positive")
                if self.N_FFT % self.HOP_LENGTH != 0:
                        raise ValueError("N_FFT must be divisible by HOP_LENGTH")
                if self.WINDOW == "hann" and self.N_FFT // self.HOP_LENGTH not in (2, 4):
                        raise ValueError("Hann window needs hop = N_FFT / 2 or N_FFT / 4")
                if self.SAMPLE_RATE <= 0 or self.CHANNELS <= 0:
                        raise ValueError("SAMPLE_RATE and CHANNELS must be positive")

        @property
        def overlap_frames(self) -> int:
                return self.N_FFT - self.HOP_LENGTH

        @property
        def chunk_frames(self) -> int:
                return self.SAMPLE_RATE * self.CHUNK_DURATION_MS // 1000


CONFIG = Config()
