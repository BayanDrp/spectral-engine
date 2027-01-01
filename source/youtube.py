from dataclasses import dataclass

import yt_dlp


@dataclass
class AudioSource:
    url: str
    title: str
    duration: float | None
    ext: str
    user_agent: str = ""


def resolve_audio(url: str) -> AudioSource:
    options = {
        "format": "bestaudio[acodec!=none]/best[acodec!=none]",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=False)

    return AudioSource(
        url=info["url"],
        title=info.get("title", "Unknown"),
        duration=info.get("duration"),
        ext=info.get("ext", "unknown"),
        user_agent=info.get("http_headers", {}).get("User-Agent", ""),
    )
