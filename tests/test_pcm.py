import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np

from config import CONFIG
from source.pcm import load


class PCMTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def make_wav(self, name, channels):
        path = self.dir / name
        cmd = [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=0.2",
            "-ac", str(channels), "-ar", str(CONFIG.SAMPLE_RATE), str(path),
        ]
        subprocess.run(cmd, check=True)
        return str(path)

    def test_stereo_input(self):
        pcm = load(self.make_wav("stereo.wav", 2), CONFIG)
        self.assertEqual(pcm.ndim, 2)
        self.assertEqual(pcm.shape[1], CONFIG.CHANNELS)
        self.assertEqual(pcm.dtype, np.float32)
        self.assertLessEqual(float(np.max(np.abs(pcm))), 1.0)

    def test_mono_upmixed_to_stereo(self):
        pcm = load(self.make_wav("mono.wav", 1), CONFIG)
        self.assertEqual(pcm.shape[1], CONFIG.CHANNELS)
        np.testing.assert_allclose(pcm[:, 0], pcm[:, 1], atol=1e-6)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load(str(self.dir / "missing.wav"), CONFIG)

    def test_invalid_file(self):
        bad = self.dir / "bad.wav"
        bad.write_bytes(b"not audio")
        with self.assertRaises(RuntimeError):
            load(str(bad), CONFIG)


if __name__ == "__main__":
    unittest.main()
