import os
import re
import json
import math
import time
import wave
import shutil
import tempfile
from io import BytesIO
from typing import List, Dict, Any, Optional, Tuple

import requests
import numpy as np
# MoviePy 1.0.3 passes generators to NumPy's stack functions, which NumPy 1.24+
# rejects. Convert the input to a list first.
def _accept_iterables(func):
    def wrapper(arrays, *args, **kwargs):
        if not isinstance(arrays, (list, tuple)):
            arrays = list(arrays)
        return func(arrays, *args, **kwargs)
    return wrapper

for _name in ("vstack", "hstack", "column_stack", "stack"):
    setattr(np, _name, _accept_iterables(getattr(np, _name)))

from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter
# MoviePy 1.0.3 references Image.ANTIALIAS, which Pillow 10 removed.
if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.LANCZOS
from openai import OpenAI
from moviepy.editor import (
    AudioFileClip,
    VideoFileClip,
    ImageClip,
    CompositeVideoClip,
    CompositeAudioClip,
    concatenate_videoclips,
    concatenate_audioclips,
    vfx,
    afx,
)
from moviepy.audio.AudioClip import AudioArrayClip


VOICE_MAP = {
    "Male - Onyx (Deep & Authoritative)": "onyx",
    "Male - Echo (Warm & Conversational)": "echo",
    "Female - Nova (Energetic & Clear)": "nova",
    "Female - Shimmer (Bright & Expressive)": "shimmer",
}

FONT_CANDIDATES = {
    "Bold Sans": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "arialbd.ttf",
        "DejaVuSans-Bold.ttf",
    ],
    "Classic Serif": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "timesbd.ttf",
        "DejaVuSerif-Bold.ttf",
    ],
    "Monospace Tech": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "courbd.ttf",
        "DejaVuSansMono-Bold.ttf",
    ],
}


def _load_font(font_family: str, size: int) -> ImageFont.FreeTypeFont:
    candidates = FONT_CANDIDATES.get(font_family, FONT_CANDIDATES["Bold Sans"])
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    for fallback in FONT_CANDIDATES["Bold Sans"]:
        try:
            return ImageFont.truetype(fallback, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        return (255, 215, 0)
    try:
        return tuple(int(cleaned[i : i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return (255, 215, 0)


def generate_voice_sample(openai_api_key: str, voice_label: str) -> bytes:
    """Generates a short 2-second voice audition MP3 for the sidebar preview button."""
    client = OpenAI(api_key=openai_api_key)
    voice_id = VOICE_MAP.get(voice_label, "onyx")
    sample_text = "Hey there! Here is how my voice sounds on your next viral video."
    response = client.audio.speech.create(
        model="tts-1",
        voice=voice_id,
        input=sample_text,
        response_format="mp3",
    )
    return response.content


def generate_script_and_metadata(
    openai_api_key: str,
    topic: str,
    target_seconds: int = 30,
) -> Dict[str, Any]:
    """Generates the scene-by-scene narration, B-roll/image queries, and viral social kit."""
    client = OpenAI(api_key=openai_api_key)
    scene_count = max(4, min(8, round(target_seconds / 5.5)))

    system_prompt = (
        "You are an elite short-form video producer for YouTube Shorts, Instagram Reels, and TikTok. "
        "Return ONLY valid JSON with keys: 'hook_title', 'description', 'hashtags' (list of 8 strings with #), "
        "'thumbnail_prompt' (vivid cinematic visual description with zero embedded text), and 'scenes' "
        f"(a list of exactly {scene_count} scene objects). Each scene object must have: "
        "'narration' (punchy 1-2 sentence spoken line), 'video_query' (2-4 word stock video search phrase), "
        "'image_query' (descriptive visual search/DALL-E prompt), and 'prefer_video' (boolean)."
    )

    user_prompt = (
        f"Create a high-retention ~{target_seconds}-second video plan about: {topic}. "
        "Start scene 1 with an irresistible pattern-interrupt hook."
    )

    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.75,
    )

    raw_content = completion.choices[0].message.content or "{}"
    plan = json.loads(raw_content)

    scenes = plan.get("scenes", [])
    if not scenes:
        scenes = [
            {
                "narration": f"Here is what nobody tells you about {topic}.",
                "video_query": topic[:30],
                "image_query": f"Cinematic dramatic visual representing {topic}",
                "prefer_video": True,
            }
        ]
    plan["scenes"] = scenes
    plan.setdefault("hook_title", f"The Truth About {topic[:45]}")
    plan.setdefault("description", f"Watch till the end to learn about {topic}!")
    plan.setdefault("hashtags", ["#Shorts", "#Reels", "#TikTok", "#Viral", "#Facts"])
    plan.setdefault("thumbnail_prompt", f"Dramatic high contrast editorial photography of {topic}")
    return plan


def _synthesize_tts_line(
    client: OpenAI,
    text: str,
    voice_id: str,
    out_path: str,
) -> float:
    response = client.audio.speech.create(
        model="tts-1",
        voice=voice_id,
        input=text.strip(),
        response_format="mp3",
    )
    with open(out_path, "wb") as f:
        f.write(response.content)
    clip = AudioFileClip(out_path)
    duration = float(clip.duration)
    clip.close()
    return max(0.8, duration)


def _fetch_pexels_video(
    query: str,
    pexels_api_key: str,
    is_vertical: bool,
    used_ids: set,
    out_path: str,
) -> Optional[str]:
    if not pexels_api_key:
        return None
    orientation = "portrait" if is_vertical else "landscape"
    headers = {"Authorization": pexels_api_key}
    params = {"query": query, "orientation": orientation, "per_page": 8, "size": "medium"}
    try:
        resp = requests.get("https://api.pexels.com/videos/search", headers=headers, params=params, timeout=12)
        if resp.status_code != 200:
            return None
        videos = resp.json().get("videos", [])
        for vid in videos:
            vid_id = f"pexels_{vid.get('id')}"
            if vid_id in used_ids:
                continue
            files = vid.get("video_files", [])
            mp4_files = [f for f in files if f.get("file_type") == "video/mp4" and f.get("link")]
            if not mp4_files:
                continue
            mp4_files.sort(key=lambda x: abs((x.get("width") or 1080) - (1080 if is_vertical else 1920)))
            video_url = mp4_files[0]["link"]
            v_data = requests.get(video_url, timeout=20)
            if v_data.status_code == 200 and len(v_data.content) > 50_000:
                with open(out_path, "wb") as f:
                    f.write(v_data.content)
                used_ids.add(vid_id)
                return out_path
    except Exception:
        return None
    return None


def _fetch_pixabay_video(
    query: str,
    pixabay_api_key: str,
    is_vertical: bool,
    used_ids: set,
    out_path: str,
) -> Optional[str]:
    if not pixabay_api_key:
        return None
    params = {
        "key": pixabay_api_key,
        "q": query,
        "video_type": "film",
        "per_page": 8,
        "safesearch": "true",
    }
    try:
        resp = requests.get("https://pixabay.com/api/videos/", params=params, timeout=12)
        if resp.status_code != 200:
            return None
        hits = resp.json().get("hits", [])
        for hit in hits:
            vid_id = f"pixabay_{hit.get('id')}"
            if vid_id in used_ids:
                continue
            videos_dict = hit.get("videos", {})
            stream = videos_dict.get("medium") or videos_dict.get("large") or videos_dict.get("small")
            if not stream or not stream.get("url"):
                continue
            v_data = requests.get(stream["url"], timeout=20)
            if v_data.status_code == 200 and len(v_data.content) > 50_000:
                with open(out_path, "wb") as f:
                    f.write(v_data.content)
                used_ids.add(vid_id)
                return out_path
    except Exception:
        return None
    return None


def _fetch_serpapi_image(
    query: str,
    serpapi_api_key: str,
    used_urls: set,
    out_path: str,
) -> Optional[str]:
    if not serpapi_api_key:
        return None
    params = {
        "engine": "google_images",
        "q": query,
        "api_key": serpapi_api_key,
        "num": 8,
        "safe": "active",
    }
    try:
        resp = requests.get("https://serpapi.com/search.json", params=params, timeout=12)
        if resp.status_code != 200:
            return None
        results = resp.json().get("images_results", [])
        for item in results:
            img_url = item.get("original")
            if not img_url or img_url in used_urls:
                continue
            img_resp = requests.get(img_url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
            if img_resp.status_code == 200 and len(img_resp.content) > 25_000:
                img = Image.open(BytesIO(img_resp.content)).convert("RGB")
                if img.width >= 400 and img.height >= 400:
                    img.save(out_path, format="JPEG", quality=92)
                    used_urls.add(img_url)
                    return out_path
    except Exception:
        return None
    return None


def _generate_dalle_image(
    client: OpenAI,
    prompt: str,
    is_vertical: bool,
    out_path: str,
) -> str:
    size_str = "1024x1792" if is_vertical else "1792x1024"
    clean_prompt = f"{prompt}. High-impact cinematic lighting, photorealistic, no text, no words, no watermarks."
    res = client.images.generate(
        model="dall-e-3",
        prompt=clean_prompt[:950],
        size=size_str,
        quality="standard",
        n=1,
    )
    img_url = res.data[0].url
    img_bytes = requests.get(img_url, timeout=20).content
    img = Image.open(BytesIO(img_bytes)).convert("RGB")
    img.save(out_path, format="JPEG", quality=94)
    return out_path


def _create_word_caption_clips(
    narration: str,
    duration: float,
    width: int,
    height: int,
    highlight_hex: str,
    font_family: str,
) -> List[ImageClip]:
    """Builds word-by-word Hormozi-style transparent caption overlays synced across scene duration."""
    words = [w for w in narration.strip().split() if w]
    if not words:
        return []

    chunk_size = 2 if width < height else 3
    chunks = [" ".join(words[i : i + chunk_size]) for i in range(0, len(words), chunk_size)]
    total_chars = sum(len(c) for c in chunks) or 1

    font_size = int(width * 0.068) if width < height else int(height * 0.068)
    font = _load_font(font_family, font_size)
    highlight_rgb = _hex_to_rgb(highlight_hex)

    caption_clips = []
    current_t = 0.0

    for idx, chunk in enumerate(chunks):
        weight = len(chunk) / total_chars
        chunk_dur = max(0.22, duration * weight)
        if idx == len(chunks) - 1:
            chunk_dur = max(0.22, duration - current_t)
        if current_t >= duration:
            break

        display_text = chunk.upper()
        canvas_h = int(font_size * 2.6)
        overlay = Image.new("RGBA", (width, canvas_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        bbox = draw.textbbox((0, 0), display_text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        x = (width - text_w) // 2
        y = (canvas_h - text_h) // 2

        fill_color = (*highlight_rgb, 255) if idx % 2 == 0 else (255, 255, 255, 255)
        stroke_w = max(4, font_size // 12)

        draw.text(
            (x + stroke_w, y + stroke_w),
            display_text,
            font=font,
            fill=(0, 0, 0, 180),
        )
        draw.text(
            (x, y),
            display_text,
            font=font,
            fill=fill_color,
            stroke_width=stroke_w,
            stroke_fill=(0, 0, 0, 255),
        )

        np_img = np.array(overlay)
        y_pos = int(height * 0.72) if width < height else int(height * 0.78)
        clip = (
            ImageClip(np_img, ismask=False)
            .set_start(current_t)
            .set_duration(min(chunk_dur, duration - current_t))
            .set_position(("center", y_pos))
        )
        caption_clips.append(clip)
        current_t += chunk_dur

    return caption_clips
  # ==============================================================================
# 5. AUDIO NORMALIZATION, DOUBLE-TRACK STEREO & PROCEDURAL MUSIC
# ==============================================================================
def _normalize_audio_array(arr: np.ndarray, target_dbfs: float = -15.0) -> np.ndarray:
    """Normalizes audio array RMS loudness to target dBFS with soft peak limiting."""
    if arr.size == 0:
        return arr
    rms = np.sqrt(np.mean(np.square(arr)))
    if rms < 1e-6:
        return arr
    target_linear = 10.0 ** (target_dbfs / 20.0)
    gain = target_linear / rms
    normalized = arr * gain
    # Soft limiter at -1.0 dBFS (~0.891)
    peak = np.max(np.abs(normalized))
    if peak > 0.891:
        normalized = normalized * (0.891 / peak)
    return normalized


def _apply_double_track_stereo(arr: np.ndarray, sample_rate: int = 44100, delay_ms: float = 16.0) -> np.ndarray:
    """Converts mono or stereo audio into a rich double-tracked stereo field."""
    if arr.ndim == 1:
        mono = arr
    else:
        mono = np.mean(arr, axis=1)

    delay_samples = int((delay_ms / 1000.0) * sample_rate)
    left = mono.copy()
    right = np.zeros_like(mono)
    if delay_samples < len(mono):
        right[delay_samples:] = mono[:-delay_samples] * 0.94

    # Subtle LFO stereo shimmer
    t = np.arange(len(mono)) / float(sample_rate)
    mod = 0.04 * np.sin(2.0 * np.pi * 0.35 * t)
    left = np.clip(left * (1.0 + mod), -0.95, 0.95)
    right = np.clip(right * (1.0 - mod), -0.95, 0.95)
    return np.column_stack((left, right))


def _generate_procedural_music(duration_sec: float, vibe: str, out_wav: str, sample_rate: int = 44100):
    """Synthesizes royalty-free background music on the fly using NumPy."""
    num_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False)

    if vibe == "Lo-Fi Chill":
        chords = [(261.63, 329.63, 392.00, 493.88), (220.00, 261.63, 329.63, 392.00)]
        tempo = 2.0
    elif vibe == "Dramatic Pulse":
        chords = [(146.83, 220.00, 293.66, 349.23), (130.81, 196.00, 261.63, 311.13)]
        tempo = 1.5
    else:  # Upbeat Synth
        chords = [(261.63, 329.63, 392.00, 523.25), (196.00, 246.94, 293.66, 392.00)]
        tempo = 1.25

    signal = np.zeros(num_samples, dtype=np.float32)
    bar_len = int(tempo * sample_rate)
    for start in range(0, num_samples, bar_len):
        end = min(start + bar_len, num_samples)
        seg_t = t[start:end] - t[start]
        chord = chords[(start // bar_len) % len(chords)]
        env = np.minimum(1.0, seg_t / 0.08) * np.exp(-0.65 * seg_t)
        bar_wave = sum(np.sin(2 * np.pi * freq * seg_t) for freq in chord) / len(chord)
        bass = 0.6 * np.sin(2 * np.pi * (chord[0] / 2.0) * seg_t) * np.exp(-1.5 * seg_t)
        signal[start:end] = (bar_wave + bass) * env

    # Fade out last 1.5s
    fade_samples = min(int(1.5 * sample_rate), num_samples)
    if fade_samples > 0:
        signal[-fade_samples:] *= np.linspace(1.0, 0.0, fade_samples)

    stereo = _apply_double_track_stereo(_normalize_audio_array(signal, -16.0), sample_rate)
    pcm = np.int16(np.clip(stereo, -1.0, 1.0) * 32767)
    with wave.open(out_wav, "w") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


# ==============================================================================
# 6. VIDEO CLIP CROP, KEN BURNS MOTION, WATERMARK & THUMBNAIL BUILDERS
# ==============================================================================
def _fit_clip_to_canvas(clip, target_w: int, target_h: int):
    """Center-crops and resizes any image or video clip cleanly to target dimensions."""
    cw, ch = clip.size
    target_ratio = target_w / float(target_h)
    clip_ratio = cw / float(ch)

    if clip_ratio > target_ratio:
        new_w = int(ch * target_ratio)
        x1 = (cw - new_w) // 2
        clip = clip.crop(x1=x1, y1=0, x2=x1 + new_w, y2=ch)
    elif clip_ratio < target_ratio:
        new_h = int(cw / target_ratio)
        y1 = (ch - new_h) // 2
        clip = clip.crop(x1=0, y1=y1, x2=cw, y2=y1 + new_h)

    return clip.resize((target_w, target_h))


def _apply_ken_burns(img_path: str, duration: float, target_w: int, target_h: int, zoom_in: bool = True):
    """Creates a smooth slow zoom-in or zoom-out motion clip from a static image."""
    base_im = Image.open(img_path).convert("RGB")
    # Pre-crop to exact aspect ratio at high resolution
    cw, ch = base_im.size
    target_ratio = target_w / float(target_h)
    if cw / float(ch) > target_ratio:
        nw = int(ch * target_ratio)
        base_im = base_im.crop(((cw - nw) // 2, 0, (cw + nw) // 2, ch))
    else:
        nh = int(cw / target_ratio)
        base_im = base_im.crop((0, (ch - nh) // 2, cw, (ch + nh) // 2))
    base_im = base_im.resize((int(target_w * 1.12), int(target_h * 1.12)), Image.Resampling.LANCZOS)
    arr = np.array(base_im)

    def make_frame(t):
        progress = min(1.0, max(0.0, t / max(0.01, duration)))
        scale = (1.0 + 0.08 * progress) if zoom_in else (1.08 - 0.08 * progress)
        crop_w = int(target_w * 1.12 / scale)
        crop_h = int(target_h * 1.12 / scale)
        x1 = (arr.shape[1] - crop_w) // 2
        y1 = (arr.shape[0] - crop_h) // 2
        cropped = Image.fromarray(arr[y1 : y1 + crop_h, x1 : x1 + crop_w])
        return np.array(cropped.resize((target_w, target_h), Image.Resampling.BILINEAR))

    from moviepy.video.VideoClip import VideoClip
    return VideoClip(make_frame, duration=duration).set_fps(30)


def _create_watermark_overlay(
    width: int,
    height: int,
    duration: float,
    handle_text: str = "",
    logo_bytes: bytes = None,
    position: str = "Top Right",
):
    """Generates a persistent semi-transparent corner watermark/logo overlay clip."""
    if not handle_text and not logo_bytes:
        return None

    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    pad = int(width * 0.04)

    logo_img = None
    if logo_bytes:
        try:
            logo_img = Image.open(BytesIO(logo_bytes)).convert("RGBA")
            max_logo_h = int(height * 0.055)
            ratio = max_logo_h / float(logo_img.height)
            logo_img = logo_img.resize((int(logo_img.width * ratio), max_logo_h), Image.Resampling.LANCZOS)
            # Apply subtle 85% opacity
            alpha = logo_img.split()[3].point(lambda p: int(p * 0.85))
            logo_img.putalpha(alpha)
        except Exception:
            logo_img = None

    font = _get_font("Bold Sans", max(22, int(width * 0.028)))
    text_w, text_h = (0, 0)
    if handle_text:
        bbox = draw.textbbox((0, 0), handle_text, font=font)
        text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]

    block_w = max(logo_img.width if logo_img else 0, text_w)
    block_h = (logo_img.height + 8 if logo_img else 0) + text_h

    if "Left" in position:
        x = pad
    else:
        x = width - block_w - pad

    if "Bottom" in position:
        y = height - block_h - pad
    else:
        y = pad

    cur_y = y
    if logo_img:
        canvas.paste(logo_img, (x, cur_y), logo_img)
        cur_y += logo_img.height + 8

    if handle_text:
        draw.text(
            (x, cur_y),
            handle_text,
            font=font,
            fill=(255, 255, 255, 215),
            stroke_width=2,
            stroke_fill=(0, 0, 0, 200),
        )

    return ImageClip(np.array(canvas)).set_duration(duration)


def _generate_cover_thumbnail(
    client: OpenAI,
    headline: str,
    topic: str,
    aspect_ratio: str,
    highlight_color: str,
    font_style: str,
    out_path: str,
):
    """Generates a high-contrast cover thumbnail via DALL-E 3 + bold stroked headline."""
    target_w, target_h = (1080, 1920) if aspect_ratio == "9:16" else (1920, 1080)
    dalle_size = "1024x1792" if aspect_ratio == "9:16" else "1792x1024"

    res = client.images.generate(
        model="dall-e-3",
        prompt=f"Eye-catching YouTube thumbnail background, dramatic lighting, vibrant colors, no text: {topic}",
        size=dalle_size,
        quality="standard",
        n=1,
    )
    img_bytes = requests.get(res.data[0].url, timeout=20).content
    bg = Image.open(BytesIO(img_bytes)).convert("RGB")
    bg = ImageEnhance.Contrast(bg).enhance(1.22)
    bg = ImageEnhance.Color(bg).enhance(1.18)

    # Fit to target aspect
    cw, ch = bg.size
    ratio = target_w / float(target_h)
    if cw / float(ch) > ratio:
        nw = int(ch * ratio)
        bg = bg.crop(((cw - nw) // 2, 0, (cw + nw) // 2, ch))
    else:
        nh = int(cw / ratio)
        bg = bg.crop((0, (ch - nh) // 2, cw, (ch + nh) // 2))
    bg = bg.resize((target_w, target_h), Image.Resampling.LANCZOS).convert("RGBA")

    # Dark bottom vignette for text legibility
    grad = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grad)
    for y in range(int(target_h * 0.45), target_h):
        alpha = int(210 * ((y - target_h * 0.45) / (target_h * 0.55)))
        gdraw.line([(0, y), (target_w, y)], fill=(0, 0, 0, alpha))
    bg = Image.alpha_composite(bg, grad)

    draw = ImageDraw.Draw(bg)
    font_size = int(target_w * 0.095) if aspect_ratio == "9:16" else int(target_h * 0.11)
    font = _get_font(font_style, font_size)

    words = headline.upper().split()
    lines, cur = [], []
    for w in words:
        test = " ".join(cur + [w])
        if draw.textbbox((0, 0), test, font=font)[2] <= target_w * 0.86:
            cur.append(w)
        else:
            if cur:
                lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))

    y_text = int(target_h * 0.62)
    for i, line in enumerate(lines[:3]):
        bbox = draw.textbbox((0, 0), line, font=font)
        lw = bbox[2] - bbox[0]
        lh = bbox[3] - bbox[1]
        lx = (target_w - lw) // 2
        color = highlight_color if i % 2 == 1 else "#FFFFFF"
        draw.text(
            (lx, y_text),
            line,
            font=font,
            fill=color,
            stroke_width=max(4, int(font_size * 0.08)),
            stroke_fill="#000000",
        )
        y_text += int(lh * 1.25)

    bg.convert("RGB").save(out_path, "PNG")
    return out_path


# ==============================================================================
# 7. MAIN VIDEO ASSEMBLY PIPELINE (FROM EDITABLE STORYBOARD PLAN)
# ==============================================================================
def render_video_from_plan(
    plan: dict,
    openai_key: str,
    serpapi_key: str = "",
    pexels_key: str = "",
    pixabay_key: str = "",
    voice_name: str = "onyx",
    aspect_ratio: str = "9:16",
    broll_mode: str = "Hybrid (Video B-Roll + AI Images)",
    enable_ken_burns: bool = True,
    enable_captions: bool = True,
    highlight_color: str = "#FFD700",
    font_style: str = "Bold Sans",
    music_source: str = "Built-in Procedural Synth",
    music_vibe: str = "Upbeat Synth",
    custom_music_path: str = None,
    normalize_audio: bool = True,
    stereo_double_track: bool = True,
    handle_text: str = "",
    logo_bytes: bytes = None,
    watermark_pos: str = "Top Right",
    generate_thumbnail: bool = True,
    progress_callback=None,
) -> dict:
    """Renders the complete MP4 video, stereo audio, captions, watermark, and thumbnail."""
    client = OpenAI(api_key=openai_key)
    temp_dir = tempfile.mkdtemp(prefix="ai_studio_")
    target_w, target_h = (1080, 1920) if aspect_ratio == "9:16" else (1920, 1080)
    orientation = "portrait" if aspect_ratio == "9:16" else "landscape"

    scenes = plan.get("scenes", [])
    used_video_ids = set()
    scene_video_clips = []
    voice_audio_arrays = []
    sample_rate = 44100

    for idx, scene in enumerate(scenes):
        if progress_callback:
            progress_callback(int(10 + (idx / max(1, len(scenes))) * 65), f"Building Scene {idx + 1}/{len(scenes)}...")

        narration = scene.get("narration", "").strip()
        video_query = scene.get("video_query", narration[:30]).strip()
        image_prompt = scene.get("image_prompt", narration).strip()

        # 1. Generate Voiceover TTS
        tts_path = os.path.join(temp_dir, f"voice_{idx}.mp3")
        speech = client.audio.speech.create(
            model="tts-1",
            voice=voice_name.lower(),
            input=narration or "Check this out.",
        )
        speech.stream_to_file(tts_path)
        voice_clip = AudioFileClip(tts_path)
        dur = max(1.2, voice_clip.duration + 0.15)

        v_arr = voice_clip.to_soundarray(fps=sample_rate)
        if v_arr.ndim > 1:
            v_arr = np.mean(v_arr, axis=1)
        # Pad array to match scene duration
        pad_len = max(0, int(dur * sample_rate) - len(v_arr))
        if pad_len > 0:
            v_arr = np.concatenate([v_arr, np.zeros(pad_len, dtype=v_arr.dtype)])
        voice_audio_arrays.append(v_arr[: int(dur * sample_rate)])
        voice_clip.close()

        # 2. Fetch Visual Asset (B-Roll Video or Image)
        visual_clip = None
        use_video = (
            broll_mode == "Stock Video B-Roll Only (Pexels/Pixabay)"
            or (broll_mode == "Hybrid (Video B-Roll + AI Images)" and idx % 2 == 0)
        )

        if use_video and (pexels_key or pixabay_key):
            vid_path = None
            if idx % 4 == 0 and pexels_key:
                vid_path = _fetch_pexels_video(video_query, pexels_key, orientation, used_video_ids, temp_dir)
                if not vid_path and pixabay_key:
                    vid_path = _fetch_pixabay_video(video_query, pixabay_key, orientation, used_video_ids, temp_dir)
            else:
                if pixabay_key:
                    vid_path = _fetch_pixabay_video(video_query, pixabay_key, orientation, used_video_ids, temp_dir)
                if not vid_path and pexels_key:
                    vid_path = _fetch_pexels_video(video_query, pexels_key, orientation, used_video_ids, temp_dir)

            if vid_path and os.path.exists(vid_path):
                try:
                    raw_v = VideoFileClip(vid_path).without_audio()
                    if raw_v.duration < dur:
                        loops = math.ceil(dur / max(0.5, raw_v.duration))
                        raw_v = concatenate_videoclips([raw_v] * loops)
                    raw_v = raw_v.subclip(0, dur)
                    visual_clip = _fit_clip_to_canvas(raw_v, target_w, target_h).set_fps(30)
                except Exception:
                    visual_clip = None

        if visual_clip is None:
            img_path = _fetch_serpapi_image(video_query, serpapi_key, temp_dir, idx)
            if not img_path:
                img_path = _generate_dalle_image(image_prompt, client, aspect_ratio, temp_dir, idx)

            if enable_ken_burns:
                visual_clip = _apply_ken_burns(img_path, dur, target_w, target_h, zoom_in=(idx % 2 == 0))
            else:
                base_ic = ImageClip(img_path).set_duration(dur)
                visual_clip = _fit_clip_to_canvas(base_ic, target_w, target_h).set_fps(30)

        # 3. Burn Word-by-Word Hormozi Captions
        if enable_captions and narration:
            words = narration.split()
            chunk_size = 3
            chunks = [words[i : i + chunk_size] for i in range(0, len(words), chunk_size)]
            total_words = len(words)
            caption_clips = []
            cur_t = 0.0
            for chunk in chunks:
                for w_i in range(len(chunk)):
                    w_dur = dur / max(1, total_words)
                    frame_rgba = _create_hormozi_caption_frame(
                        chunk, w_i, target_w, target_h, highlight_color, font_style
                    )
                    c_clip = ImageClip(frame_rgba).set_start(cur_t).set_duration(w_dur)
                    caption_clips.append(c_clip)
                    cur_t += w_dur
            visual_clip = CompositeVideoClip([visual_clip] + caption_clips, size=(target_w, target_h))

        scene_video_clips.append(visual_clip)

    if progress_callback:
        progress_callback(80, "Mixing stereo normalized audio & watermarks...")

    final_video = concatenate_videoclips(scene_video_clips, method="compose")
    total_dur = final_video.duration

    # 4. Assemble Normalized Stereo Voice + Auto-Ducked Music
    full_voice = np.concatenate(voice_audio_arrays) if voice_audio_arrays else np.zeros(int(total_dur * sample_rate))
    if normalize_audio:
        full_voice = _normalize_audio_array(full_voice, target_dbfs=-15.0)
    if stereo_double_track:
        voice_stereo = _apply_double_track_stereo(full_voice, sample_rate)
    else:
        voice_stereo = np.column_stack((full_voice, full_voice))

    mixed_audio = voice_stereo

    music_wav_path = None
    if music_source == "Built-in Procedural Synth" and music_vibe != "None":
        music_wav_path = os.path.join(temp_dir, "proc_music.wav")
        _generate_procedural_music(total_dur, music_vibe, music_wav_path, sample_rate)
    elif custom_music_path and os.path.exists(custom_music_path):
        music_wav_path = custom_music_path

    if music_wav_path and os.path.exists(music_wav_path):
        try:
            m_clip = AudioFileClip(music_wav_path)
            m_arr = m_clip.to_soundarray(fps=sample_rate)
            m_clip.close()
            if m_arr.ndim == 1:
                m_arr = np.column_stack((m_arr, m_arr))
            # Loop or trim to match voice array length
            target_len = len(mixed_audio)
            if len(m_arr) < target_len:
                reps = math.ceil(target_len / max(1, len(m_arr)))
                m_arr = np.tile(m_arr, (reps, 1))
            m_arr = m_arr[:target_len]

            if normalize_audio:
                m_arr = _normalize_audio_array(m_arr, target_dbfs=-16.0)
            if stereo_double_track:
                m_arr = _apply_double_track_stereo(m_arr, sample_rate, delay_ms=22.0)

            # Auto-duck music to 13% under voiceover + 1.5s fade out
            ducked = m_arr * 0.13
            fade_n = min(int(1.5 * sample_rate), target_len)
            if fade_n > 0:
                ducked[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)[:, None]

            mixed_audio = mixed_audio + ducked
        except Exception:
            pass

    if normalize_audio:
        mixed_audio = _normalize_audio_array(mixed_audio, target_dbfs=-14.0)

    final_audio_clip = AudioArrayClip(np.clip(mixed_audio, -0.98, 0.98), fps=sample_rate)
    final_video = final_video.set_audio(final_audio_clip)

    # 5. Apply Persistent Brand Watermark / Logo
    wm_clip = _create_watermark_overlay(
        target_w, target_h, total_dur, handle_text, logo_bytes, watermark_pos
    )
    if wm_clip is not None:
        final_video = CompositeVideoClip([final_video, wm_clip], size=(target_w, target_h))

    if progress_callback:
        progress_callback(90, "Encoding final 192kbps stereo MP4...")

    out_mp4 = os.path.join(temp_dir, "final_studio_video.mp4")
    final_video.write_videofile(
        out_mp4,
        fps=30,
        codec="libx264",
        audio_codec="aac",
        audio_bitrate="192k",
        preset="medium",
        threads=4,
        logger=None,
    )

    with open(out_mp4, "rb") as f:
        video_bytes = f.read()

    # 6. Optional Cover Thumbnail
    thumb_bytes = None
    if generate_thumbnail:
        if progress_callback:
            progress_callback(96, "Generating cover thumbnail...")
        try:
            thumb_path = os.path.join(temp_dir, "thumbnail.png")
            _generate_cover_thumbnail(
                client=client,
                headline=plan.get("thumbnail_headline", "WATCH THIS"),
                topic=scenes[0].get("image_prompt", "viral story") if scenes else "viral story",
                aspect_ratio=aspect_ratio,
                highlight_color=highlight_color,
                font_style=font_style,
                out_path=thumb_path,
            )
            with open(thumb_path, "rb") as tf:
                thumb_bytes = tf.read()
        except Exception:
            thumb_bytes = None

    if progress_callback:
        progress_callback(100, "Render complete!")

    return {
        "video_bytes": video_bytes,
        "thumbnail_bytes": thumb_bytes,
        "plan": plan,
    }
