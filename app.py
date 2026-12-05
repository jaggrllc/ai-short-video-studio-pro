import inspect
import io
import os
import uuid
import zipfile
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Optional

import streamlit as st
from PIL import Image, ImageDraw, ImageFont

from video_engine import (
    generate_script_and_metadata,
    render_video_from_plan,
    generate_voice_sample,
)

# ==========================================
# CONSTANTS
# ==========================================
APP_DIR = Path(__file__).resolve().parent
MUSIC_DIR = APP_DIR / "music"
MAX_BATCH_PROMPTS = 5
MAX_HISTORY_ITEMS = 10
MUSIC_EXTS = (".mp3", ".wav", ".m4a")

# UI label -> voice ID. generate_voice_sample() takes the label;
# render_video_from_plan() takes the lowercase voice ID.
VOICE_OPTIONS = {
    "Male - Onyx (Deep & Authoritative)": "onyx",
    "Male - Echo (Warm & Conversational)": "echo",
    "Female - Nova (Energetic & Clear)": "nova",
    "Female - Shimmer (Bright & Expressive)": "shimmer",
}
FONT_STYLES = ["Bold Sans", "Classic Serif", "Monospace Tech"]
WATERMARK_POSITIONS = ["Top Right", "Top Left", "Bottom Right", "Bottom Left"]
ASPECT_OPTIONS = {
    "9:16 Vertical (Shorts / Reels / TikTok)": "9:16",
    "16:9 Horizontal (YouTube Widescreen)": "16:9",
}
BROLL_MODES = [
    "Hybrid (Video B-Roll + AI Images)",
    "Stock Video B-Roll Only (Pexels/Pixabay)",
    "Images Only (Ken Burns Zoom)",
]
MUSIC_SOURCES = [
    "Built-in Procedural Synth",
    "Custom GitHub Track (music/ folder)",
    "Upload .MP3 Now",
    "None (Voiceover Only)",
]
SYNTH_VIBES = ["Upbeat Synth", "Lo-Fi Chill", "Dramatic Pulse"]

PREVIEW_FONT_FILES = {
    "Bold Sans": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "arialbd.ttf",
    ],
    "Classic Serif": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "timesbd.ttf",
    ],
    "Monospace Tech": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "courbd.ttf",
    ],
}

DEFAULT_BRAND_PRESETS = {
    "Viral Yellow (High Retention)": {
        "voice": "onyx",
        "highlight_color": "#FFD700",
        "font_style": "Bold Sans",
        "handle": "@YourChannel",
        "watermark_pos": "Top Right",
    },
    "Cyber Mint Tech": {
        "voice": "echo",
        "highlight_color": "#00F5D4",
        "font_style": "Monospace Tech",
        "handle": "@TechPulseAI",
        "watermark_pos": "Bottom Right",
    },
    "Clean Editorial": {
        "voice": "nova",
        "highlight_color": "#FF6B6B",
        "font_style": "Classic Serif",
        "handle": "@DailyBrief",
        "watermark_pos": "Top Left",
    },
}

# Parameters the installed render_video_from_plan() accepts. Options it
# doesn't support are dropped with a visible warning instead of crashing.
RENDERER_PARAMS = set(inspect.signature(render_video_from_plan).parameters)

# ==========================================
# PAGE CONFIG & STYLING
# ==========================================
st.set_page_config(
    page_title="AI Short Video Studio Pro",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .status-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-right: 8px;
        margin-bottom: 6px;
        background-color: #1A1D26;
        border: 1px solid #2E3446;
    }
    .pill-ok { color: #00E676; border-color: #00E67655; }
    .pill-warn { color: #FFD740; border-color: #FFD74055; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# SESSION STATE
# ==========================================
_SESSION_DEFAULTS = {
    "brand_presets": deepcopy(DEFAULT_BRAND_PRESETS),
    "voice_samples": {},        # voice label -> mp3 bytes
    "storyboard_plan": None,
    "plan_version": 0,          # bumped on each new draft so widget keys reset
    "render_history": [],       # newest first, capped at MAX_HISTORY_ITEMS
    "active_result": None,
    "batch_zip": None,
    "batch_zip_name": None,
}
for _key, _value in _SESSION_DEFAULTS.items():
    st.session_state.setdefault(_key, deepcopy(_value))


# ==========================================
# HELPERS
# ==========================================
def get_secret_or_env(key_name: str) -> str:
    try:
        if key_name in st.secrets:
            return str(st.secrets[key_name]).strip()
    except Exception:
        pass
    return os.environ.get(key_name, "").strip()


def list_custom_music_files() -> list:
    if not MUSIC_DIR.is_dir():
        return []
    return sorted(
        f.name for f in MUSIC_DIR.iterdir()
        if f.is_file() and f.name.lower().endswith(MUSIC_EXTS)
    )


def as_text(value) -> str:
    """Converts a str, list, or None from a render result into display text."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(str(v) for v in value)
    return str(value)


def clamp_progress(value) -> int:
    try:
        return max(0, min(100, int(value)))
    except (TypeError, ValueError):
        return 0


def make_progress_callback(progress_bar, base: int = 0):
    """Maps the engine's 0-100 progress onto the bar, starting at `base`."""
    def _callback(pct, msg):
        scaled = base + (clamp_progress(pct) * (100 - base)) // 100
        progress_bar.progress(clamp_progress(scaled), text=str(msg))
    return _callback


def load_preview_font(font_style: str, size: int):
    for path in PREVIEW_FONT_FILES.get(font_style, PREVIEW_FONT_FILES["Bold Sans"]):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)  # Pillow 10.1+
    except TypeError:
        return ImageFont.load_default()


def prepare_plan_for_render(plan: dict) -> dict:
    """Returns a copy of the plan with the keys the renderer reads.

    generate_script_and_metadata() returns 'image_query'; the renderer reads
    'image_prompt'. Copying here means the original plan is left untouched.
    """
    prepared = deepcopy(plan)
    for scene in prepared.get("scenes", []):
        narration = scene.get("narration", "") or ""
        scene["image_prompt"] = scene.get("image_query") or narration
        scene["video_query"] = scene.get("video_query") or narration[:30]
    return prepared


def preflight_error(render_kwargs: dict) -> Optional[str]:
    """Returns a message if the settings can't produce a render, else None."""
    if not render_kwargs.get("openai_key"):
        return "Please enter your OpenAI API Key in the sidebar."
    music = render_kwargs.get("music_source")
    if music == "Upload .MP3 Now" and not render_kwargs.get("uploaded_music_bytes"):
        return "Upload a background track, or change the Background Music Source."
    if music == "Custom GitHub Track (music/ folder)" and not render_kwargs.get("custom_music_path"):
        return "Add an .mp3, .wav, or .m4a file to the `music/` folder, or change the Background Music Source."
    return None


def render_video(plan: dict, render_kwargs: dict, progress_callback=None) -> dict:
    """Renders one video and fills in the result fields the UI depends on."""
    prepared = prepare_plan_for_render(plan)

    supported = {k: v for k, v in render_kwargs.items() if k in RENDERER_PARAMS}
    ignored = [k for k, v in render_kwargs.items() if k not in RENDERER_PARAMS and v is not None]
    if ignored:
        st.warning(
            "The renderer ignored these settings because video_engine.py doesn't accept them: "
            + ", ".join(ignored)
        )

    result = render_video_from_plan(
        plan=prepared,
        progress_callback=progress_callback,
        **supported,
    )
    if not isinstance(result, dict) or not result.get("video_bytes"):
        raise RuntimeError("The renderer returned no video data.")

    now = datetime.now()
    uid = uuid.uuid4().hex[:8]
    hook = prepared.get("hook_title")

    result.setdefault("id", uid)
    result.setdefault("title", hook or "Untitled Short")
    result.setdefault("viral_hooks", [hook] if hook else [])
    result.setdefault("description", prepared.get("description", ""))
    result.setdefault("hashtags", prepared.get("hashtags", []))
    result.setdefault("aspect_ratio", render_kwargs.get("aspect_ratio", "9:16"))
    result.setdefault("timestamp", now.strftime("%Y-%m-%d %H:%M"))
    result.setdefault("video_filename", f"ai_short_{now:%Y%m%d_%H%M%S}_{uid}.mp4")
    if result.get("thumbnail_bytes"):
        result.setdefault("thumbnail_filename", f"ai_short_cover_{now:%Y%m%d_%H%M%S}_{uid}.png")
    return result


def store_result(result: dict) -> None:
    st.session_state["active_result"] = result
    history = st.session_state["render_history"]
    history.insert(0, result)
    del history[MAX_HISTORY_ITEMS:]


def build_post_kit(prompt: str, result: dict) -> str:
    hooks = "\n".join(as_text(h) for h in (result.get("viral_hooks") or []))
    return (
        f"PROMPT: {prompt}\n\n"
        f"HOOKS:\n{hooks}\n\n"
        f"DESCRIPTION:\n{as_text(result.get('description'))}\n\n"
        f"HASHTAGS:\n{as_text(result.get('hashtags'))}\n"
    )


def run_batch(prompts: list, render_kwargs: dict) -> None:
    """Renders each prompt, keeping successes even if other prompts fail."""
    total = len(prompts)
    overall_bar = st.progress(0, text=f"Starting batch of {total} videos...")
    zip_buffer = io.BytesIO()
    succeeded = 0
    failures = []

    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, item_prompt in enumerate(prompts):
            overall_bar.progress(
                clamp_progress(idx / total * 100),
                text=f"Generating video {idx + 1} of {total}: {item_prompt[:42]}...",
            )
            try:
                plan = generate_script_and_metadata(
                    openai_api_key=render_kwargs["openai_key"],
                    topic=item_prompt,
                )
                result = render_video(plan, render_kwargs)
                store_result(result)

                folder = f"video_{idx + 1:02d}"
                zf.writestr(f"{folder}/{result['video_filename']}", result["video_bytes"])
                if result.get("thumbnail_bytes"):
                    zf.writestr(f"{folder}/{result['thumbnail_filename']}", result["thumbnail_bytes"])
                zf.writestr(f"{folder}/viral_post_kit.txt", build_post_kit(item_prompt, result))
                succeeded += 1
            except Exception as exc:
                failures.append(f"'{item_prompt[:60]}': {exc}")

    overall_bar.progress(100, text="Batch complete!")

    if succeeded:
        st.session_state["batch_zip"] = zip_buffer.getvalue()
        st.session_state["batch_zip_name"] = f"shorts_batch_{datetime.now():%Y%m%d_%H%M}.zip"
        st.success(f"Generated {succeeded} of {total} videos.")
    else:
        st.session_state["batch_zip"] = None
        st.error("No videos were generated in this batch.")

    for message in failures:
        st.warning(f"Failed: {message}")


def render_live_style_preview(
    aspect_ratio: str,
    highlight_color: str,
    font_style: str,
    handle_text: str,
    watermark_pos: str,
    logo_bytes: Optional[bytes] = None,
) -> Image.Image:
    """Zero-cost local Pillow preview of captions, watermark, and aspect ratio."""
    is_vertical = aspect_ratio == "9:16"
    w, h = (360, 640) if is_vertical else (640, 360)

    img = Image.new("RGB", (w, h), (18, 22, 33))
    draw = ImageDraw.Draw(img)

    for y in range(h):
        ratio = y / max(h, 1)
        draw.line(
            [(0, y), (w, y)],
            fill=(int(18 + 26 * ratio), int(22 + 18 * ratio), int(38 + 42 * ratio)),
        )

    margin = 18
    draw.rectangle([margin, margin, w - margin, h - margin], outline=(65, 75, 105), width=1)

    cap_font = load_preview_font(font_style, 28 if is_vertical else 30)
    wm_font = load_preview_font(font_style, 14)
    tag_font = load_preview_font(font_style, 12)

    badge_text = "9:16 VERTICAL PREVIEW" if is_vertical else "16:9 WIDESCREEN PREVIEW"
    draw.text((28, h - 36), badge_text, fill=(150, 160, 185), font=tag_font)

    if handle_text.strip():
        bbox = draw.textbbox((0, 0), handle_text, font=wm_font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad = 26
        pos_map = {
            "Top Right": (w - tw - pad, pad),
            "Top Left": (pad, pad),
            "Bottom Right": (w - tw - pad, h - th - pad - 18),
            "Bottom Left": (pad, h - th - pad - 18),
        }
        wx, wy = pos_map.get(watermark_pos, (w - tw - pad, pad))
        draw.text((wx + 1, wy + 1), handle_text, fill=(0, 0, 0), font=wm_font)
        draw.text((wx, wy), handle_text, fill=(235, 240, 250), font=wm_font)

    if logo_bytes:
        try:
            logo = Image.open(io.BytesIO(logo_bytes)).convert("RGBA")
            logo.thumbnail((54, 54))
            img.paste(logo, (26, 26), logo)
        except Exception:
            pass

    cy = int(h * 0.56) if is_vertical else int(h * 0.62)
    for idx, (text, color) in enumerate([("STOP SCROLLING", "#FFFFFF"), ("WATCH THIS", highlight_color)]):
        bbox = draw.textbbox((0, 0), text, font=cap_font)
        tw = bbox[2] - bbox[0]
        tx = (w - tw) // 2
        ty = cy + idx * 38
        for ox in (-2, 0, 2):
            for oy in (-2, 0, 2):
                if ox != 0 or oy != 0:
                    draw.text((tx + ox, ty + oy), text, fill=(0, 0, 0), font=cap_font)
        draw.text((tx, ty), text, fill=color, font=cap_font)

    return img


# ==========================================
# SIDEBAR: API KEYS, BRAND KIT & AUDIO/VISUALS
# ==========================================
with st.sidebar:
    st.title("🎬 Studio Controls")

    with st.expander("🔑 API Keys (Auto-Loaded from Secrets)", expanded=False):
        openai_key = st.text_input(
            "OpenAI API Key (Required)",
            value=get_secret_or_env("OPENAI_API_KEY"),
            type="password",
        )
        serpapi_key = st.text_input(
            "SerpAPI Key (Optional Image Search)",
            value=get_secret_or_env("SERPAPI_API_KEY"),
            type="password",
        )
        pexels_key = st.text_input(
            "Pexels API Key (Optional HD Video B-Roll)",
            value=get_secret_or_env("PEXELS_API_KEY"),
            type="password",
        )
        pixabay_key = st.text_input(
            "Pixabay API Key (Optional HD Video B-Roll)",
            value=get_secret_or_env("PIXABAY_API_KEY"),
            type="password",
        )

    st.subheader("🎨 Brand Kit & Presets")
    preset_names = list(st.session_state["brand_presets"].keys())
    selected_preset = st.selectbox("Load Brand Preset", preset_names)
    active_preset = st.session_state["brand_presets"][selected_preset]

    aspect_label = st.radio("Export Aspect Ratio", list(ASPECT_OPTIONS.keys()), index=0)
    aspect_ratio = ASPECT_OPTIONS[aspect_label]

    voice_labels = list(VOICE_OPTIONS.keys())
    default_voice_idx = next(
        (i for i, label in enumerate(voice_labels) if VOICE_OPTIONS[label] == active_preset["voice"]),
        0,
    )
    selected_voice_label = st.selectbox("Voiceover Talent", voice_labels, index=default_voice_idx)
    selected_voice = VOICE_OPTIONS[selected_voice_label]

    if st.button("🔊 Preview Selected Voice", use_container_width=True):
        if not openai_key:
            st.error("Enter your OpenAI API key first to preview voices.")
        elif selected_voice_label not in st.session_state["voice_samples"]:
            with st.spinner("Generating 2-second voice audition..."):
                try:
                    st.session_state["voice_samples"][selected_voice_label] = generate_voice_sample(
                        openai_api_key=openai_key,
                        voice_label=selected_voice_label,
                    )
                except Exception as exc:
                    st.error(f"Voice preview failed: {exc}")

    # Outside the button block so the player survives reruns.
    if selected_voice_label in st.session_state["voice_samples"]:
        st.audio(st.session_state["voice_samples"][selected_voice_label], format="audio/mp3")

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        highlight_color = st.color_picker("Caption Highlight", value=active_preset["highlight_color"])
    with col_c2:
        font_idx = (
            FONT_STYLES.index(active_preset["font_style"])
            if active_preset["font_style"] in FONT_STYLES
            else 0
        )
        font_style = st.selectbox("Font Style", FONT_STYLES, index=font_idx)

    handle_text = st.text_input("Corner Watermark (@Handle)", value=active_preset["handle"])
    wm_idx = (
        WATERMARK_POSITIONS.index(active_preset["watermark_pos"])
        if active_preset["watermark_pos"] in WATERMARK_POSITIONS
        else 0
    )
    watermark_pos = st.selectbox("Watermark Position", WATERMARK_POSITIONS, index=wm_idx)

    uploaded_logo = st.file_uploader("Brand Logo Overlay (PNG/JPG)", type=["png", "jpg", "jpeg"])
    logo_bytes = uploaded_logo.getvalue() if uploaded_logo else None

    with st.expander("💾 Save Current Style as New Preset"):
        new_preset_name = st.text_input("New Preset Name", placeholder="e.g., Finance Gold")
        if st.button("Save Brand Preset", use_container_width=True):
            name = new_preset_name.strip()
            if not name:
                st.warning("Enter a preset name first.")
            elif name in DEFAULT_BRAND_PRESETS:
                st.warning("That name is reserved for a built-in preset. Choose another.")
            else:
                st.session_state["brand_presets"][name] = {
                    "voice": selected_voice,
                    "highlight_color": highlight_color,
                    "font_style": font_style,
                    "handle": handle_text,
                    "watermark_pos": watermark_pos,
                }
                st.success(f"Saved '{name}'!")
                st.rerun()

    st.subheader("🎥 Visuals & Stereo Audio")
    broll_mode = st.selectbox("Visual B-Roll Source", BROLL_MODES)
    enable_ken_burns = st.checkbox("Ken Burns Smooth Zoom (Images)", value=True)
    enable_hormozi = st.checkbox("Word-by-Word Hormozi Captions", value=True)
    generate_thumbnail = st.checkbox("Auto-Generate Cover Thumbnail (DALL-E 3)", value=True)

    music_source = st.selectbox("Background Music Source", MUSIC_SOURCES)
    synth_vibe = "Upbeat Synth"
    custom_music_path = None
    uploaded_music_bytes = None

    if music_source == "Built-in Procedural Synth":
        synth_vibe = st.selectbox("Synth Vibe", SYNTH_VIBES)
    elif music_source == "Custom GitHub Track (music/ folder)":
        repo_tracks = list_custom_music_files()
        if repo_tracks:
            chosen_track = st.selectbox("Select Repo Track", repo_tracks)
            custom_music_path = str(MUSIC_DIR / chosen_track)
        else:
            st.info("No .mp3, .wav, or .m4a files found in the `music/` folder yet.")
    elif music_source == "Upload .MP3 Now":
        up_audio = st.file_uploader("Upload Background Audio", type=["mp3", "wav", "m4a"])
        if up_audio:
            uploaded_music_bytes = up_audio.getvalue()

    normalize_audio = st.checkbox("Normalize Loudness (RMS -15 dBFS)", value=True)
    double_track_stereo = st.checkbox("Double-Track Stereo Widening", value=True)

# ==========================================
# RENDER SETTINGS (keys match render_video_from_plan parameters)
# ==========================================
render_kwargs = dict(
    openai_key=openai_key,
    serpapi_key=serpapi_key,
    pexels_key=pexels_key,
    pixabay_key=pixabay_key,
    voice_name=selected_voice,
    aspect_ratio=aspect_ratio,
    broll_mode=broll_mode,
    enable_ken_burns=enable_ken_burns,
    enable_captions=enable_hormozi,
    highlight_color=highlight_color,
    font_style=font_style,
    music_source=music_source,
    music_vibe=synth_vibe,
    custom_music_path=custom_music_path,
    uploaded_music_bytes=uploaded_music_bytes,
    normalize_audio=normalize_audio,
    stereo_double_track=double_track_stereo,
    handle_text=handle_text,
    logo_bytes=logo_bytes,
    watermark_pos=watermark_pos,
    generate_thumbnail=generate_thumbnail,
)

# ==========================================
# MAIN WORKSPACE: STATUS BAR & TABS
# ==========================================
st.title("🎬 AI Short Video Studio Pro")
st.caption("One prompt → Script, B-Roll, Stereo Voiceover, Hormozi Captions, Cover Thumbnail & Viral Kit.")

est_cost = "$0.08–$0.14" if generate_thumbnail else "$0.04–$0.07"
openai_pill = (
    '<span class="status-pill pill-ok">OpenAI ✅</span>'
    if openai_key
    else '<span class="status-pill pill-warn">OpenAI Missing ⚠️</span>'
)
broll_pill = (
    '<span class="status-pill pill-ok">HD B-Roll Ready ✅</span>'
    if (pexels_key or pixabay_key)
    else '<span class="status-pill pill-warn">B-Roll Keys Optional (AI Image Fallback)</span>'
)
serp_pill = (
    '<span class="status-pill pill-ok">SerpAPI ✅</span>'
    if serpapi_key
    else '<span class="status-pill pill-warn">SerpAPI Optional</span>'
)
cost_pill = f'<span class="status-pill">Est. Cost: {est_cost} / video</span>'
st.markdown(f"{openai_pill}{broll_pill}{serp_pill}{cost_pill}", unsafe_allow_html=True)

tab_single, tab_batch, tab_gallery = st.tabs(
    [
        "🎥 Single Video & Storyboard Studio",
        "⚡ Batch Video Generator (3–5 Prompts)",
        f"🗂️ Session Production Gallery ({len(st.session_state['render_history'])})",
    ]
)

# ==========================================
# TAB 1: SINGLE VIDEO & STORYBOARD STUDIO
# ==========================================
with tab_single:
    col_main, col_preview = st.columns([1.65, 1.0], gap="large")

    with col_main:
        prompt_input = st.text_area(
            "Enter Your Single Video Topic or Prompt",
            placeholder="Example: 3 psychological tricks that make people immediately trust you...",
            height=110,
        )

        workflow_mode = st.radio(
            "Production Workflow",
            [
                "🚀 One-Click Auto-Generate (Instant Full Render)",
                "✍️ Two-Step Storyboard Mode (Edit Script & B-Roll Queries First)",
            ],
            horizontal=True,
        )

        if workflow_mode.startswith("🚀"):
            if st.button("🎬 Generate Complete Video Now", type="primary", use_container_width=True):
                error = preflight_error(render_kwargs)
                if error:
                    st.error(error)
                elif not prompt_input.strip():
                    st.warning("Please enter a topic prompt first.")
                else:
                    progress_bar = st.progress(0, text="Writing viral script & scene plan...")
                    try:
                        plan = generate_script_and_metadata(
                            openai_api_key=openai_key,
                            topic=prompt_input.strip(),
                        )
                        progress_bar.progress(25, text="Rendering visuals, voiceover & stereo mix...")
                        result = render_video(
                            plan,
                            render_kwargs,
                            progress_callback=make_progress_callback(progress_bar, base=25),
                        )
                        progress_bar.progress(100, text="Render complete!")
                        store_result(result)
                    except Exception as exc:
                        st.error(f"Video generation failed: {exc}")
        else:
            if st.button("📝 Step 1: Draft Script & Storyboard Plan", use_container_width=True):
                if not openai_key:
                    st.error("Please enter your OpenAI API Key in the sidebar.")
                elif not prompt_input.strip():
                    st.warning("Please enter a topic prompt first.")
                else:
                    with st.spinner("Drafting scenes, narration, and viral hooks..."):
                        try:
                            plan = generate_script_and_metadata(
                                openai_api_key=openai_key,
                                topic=prompt_input.strip(),
                            )
                            st.session_state["storyboard_plan"] = plan
                            st.session_state["plan_version"] += 1
                        except Exception as exc:
                            st.error(f"Could not generate storyboard: {exc}")

            plan = st.session_state["storyboard_plan"]
            if plan is not None:
                version = st.session_state["plan_version"]
                st.markdown("### 🎞️ Editable Scene Storyboard")
                plan["hook_title"] = st.text_input(
                    "Cover Thumbnail Headline",
                    value=plan.get("hook_title", ""),
                    key=f"hook_{version}",
                )

                for idx, scene in enumerate(plan.get("scenes", [])):
                    with st.container():
                        st.markdown(f"**Scene {idx + 1}**")
                        sc_col1, sc_col2 = st.columns([1.4, 1.0])
                        with sc_col1:
                            scene["narration"] = st.text_area(
                                f"Voiceover Line #{idx + 1}",
                                value=scene.get("narration", ""),
                                height=72,
                                key=f"narr_{version}_{idx}",
                            )
                        with sc_col2:
                            scene["video_query"] = st.text_input(
                                f"B-Roll Query #{idx + 1}",
                                value=scene.get("video_query", ""),
                                key=f"vq_{version}_{idx}",
                            )
                            scene["image_query"] = st.text_input(
                                f"AI Image Prompt #{idx + 1}",
                                value=scene.get("image_query", ""),
                                key=f"iq_{version}_{idx}",
                            )

                if st.button("🎬 Step 2: Render Approved Storyboard", type="primary", use_container_width=True):
                    error = preflight_error(render_kwargs)
                    if error:
                        st.error(error)
                    else:
                        progress_bar = st.progress(0, text="Starting final render...")
                        try:
                            result = render_video(
                                plan,
                                render_kwargs,
                                progress_callback=make_progress_callback(progress_bar),
                            )
                            progress_bar.progress(100, text="Render complete!")
                            store_result(result)
                        except Exception as exc:
                            st.error(f"Render failed: {exc}")

    with col_preview:
        st.markdown("#### 👁️ Live Brand & Caption Preview")
        preview_img = render_live_style_preview(
            aspect_ratio=aspect_ratio,
            highlight_color=highlight_color,
            font_style=font_style,
            handle_text=handle_text,
            watermark_pos=watermark_pos,
            logo_bytes=logo_bytes,
        )
        st.image(preview_img, use_container_width=True)
        st.caption("Instant zero-cost preview of your active font, highlight color, and watermark.")

    res = st.session_state["active_result"]
    if res:
        st.divider()
        st.subheader("✅ Finished Production Ready to Post")
        out_c1, out_c2, out_c3 = st.columns([1.1, 0.9, 1.2], gap="medium")

        with out_c1:
            st.markdown("**Final Stereo MP4 Video**")
            st.video(res["video_bytes"])
            st.download_button(
                "⬇️ Download Final Video (.MP4)",
                data=res["video_bytes"],
                file_name=res["video_filename"],
                mime="video/mp4",
                type="primary",
                use_container_width=True,
                key=f"active_mp4_{res['id']}",
            )

        with out_c2:
            if res.get("thumbnail_bytes"):
                st.markdown("**Auto-Generated Cover Thumbnail**")
                st.image(res["thumbnail_bytes"], use_container_width=True)
                st.download_button(
                    "⬇️ Download Cover Thumbnail (.PNG)",
                    data=res["thumbnail_bytes"],
                    file_name=res.get("thumbnail_filename", "cover.png"),
                    mime="image/png",
                    use_container_width=True,
                    key=f"active_thumb_{res['id']}",
                )

        with out_c3:
            st.markdown("**🔥 One-Click Viral Hook & Hashtag Kit**")
            hooks = res.get("viral_hooks") or []
            if hooks:
                st.text_area(
                    "Scroll-Stopping Title Ideas",
                    value="\n".join(f"• {as_text(h)}" for h in hooks),
                    height=110,
                )
            st.text_area("Post Description", value=as_text(res.get("description")), height=95)
            st.code(as_text(res.get("hashtags")), language="text")

# ==========================================
# TAB 2: BATCH VIDEO GENERATOR
# ==========================================
with tab_batch:
    st.subheader(f"⚡ Batch Video Generator (Up to {MAX_BATCH_PROMPTS} Videos in One Run)")
    st.write("Enter one video prompt per line. All videos will use your active Brand Kit, Voice, and Stereo settings.")

    batch_text = st.text_area(
        f"Batch Prompts (1 per line, max {MAX_BATCH_PROMPTS})",
        placeholder=(
            "3 daily habits that double your focus\n"
            "Why deep-sea creatures glow in the dark\n"
            "The 5-minute rule that cures procrastination"
        ),
        height=150,
    )

    if st.button("🚀 Generate All Batch Videos (.ZIP)", type="primary"):
        all_prompts = [line.strip() for line in batch_text.splitlines() if line.strip()]
        prompts = all_prompts[:MAX_BATCH_PROMPTS]
        st.session_state["batch_zip"] = None
        st.session_state["batch_zip_name"] = None

        error = preflight_error(render_kwargs)
        if error:
            st.error(error)
        elif not prompts:
            st.warning("Enter at least one prompt line above.")
        else:
            if len(all_prompts) > MAX_BATCH_PROMPTS:
                st.warning(
                    f"Only the first {MAX_BATCH_PROMPTS} prompts will run. "
                    f"The other {len(all_prompts) - MAX_BATCH_PROMPTS} were skipped."
                )
            run_batch(prompts, render_kwargs)

    if st.session_state["batch_zip"]:
        st.download_button(
            "📦 Download Complete Batch Bundle (.ZIP)",
            data=st.session_state["batch_zip"],
            file_name=st.session_state["batch_zip_name"],
            mime="application/zip",
            type="primary",
            key="batch_zip_dl",
        )

# ==========================================
# TAB 3: SESSION PRODUCTION GALLERY
# ==========================================
with tab_gallery:
    st.subheader("🗂️ Recent Renders in This Session")
    history = st.session_state["render_history"]
    if not history:
        st.info("No videos rendered yet in this session. Generate a video in Tab 1 or Tab 2 to populate your gallery.")
    else:
        if st.button("🧹 Clear Gallery"):
            history.clear()
            st.session_state["active_result"] = None
            st.rerun()

        cols = st.columns(3, gap="medium")
        for idx, item in enumerate(history):
            if not item.get("video_bytes"):
                continue
            with cols[idx % 3]:
                st.markdown(f"**{item.get('title', f'Render #{idx + 1}')}**")
                st.caption(f"Aspect: {item.get('aspect_ratio', '9:16')} • Created: {item.get('timestamp', '')}")
                st.video(item["video_bytes"])
                st.download_button(
                    "⬇️ Download MP4",
                    data=item["video_bytes"],
                    file_name=item.get("video_filename", f"short_{idx + 1}.mp4"),
                    mime="video/mp4",
                    key=f"hist_dl_{item['id']}",
                    use_container_width=True,
                )
