import os
import io
import json
import zipfile
from datetime import datetime
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

from video_engine import (
    generate_script_and_metadata,
    render_video_from_plan,
    generate_voice_sample,
)

# ==========================================
# PAGE CONFIG & STUDIO STYLING
# ==========================================
st.set_page_config(
    page_title="AI Short Video Studio Pro",
    page_icon="ðŸŽ¬",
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
    .studio-card {
        background-color: #161922;
        border: 1px solid #262B38;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================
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

if "brand_presets" not in st.session_state:
    st.session_state["brand_presets"] = DEFAULT_BRAND_PRESETS.copy()
if "voice_samples" not in st.session_state:
    st.session_state["voice_samples"] = {}
if "storyboard_plan" not in st.session_state:
    st.session_state["storyboard_plan"] = None
if "render_history" not in st.session_state:
    st.session_state["render_history"] = []
if "active_result" not in st.session_state:
    st.session_state["active_result"] = None


def get_secret_or_env(key_name: str) -> str:
    try:
        if key_name in st.secrets:
            return str(st.secrets[key_name]).strip()
    except Exception:
        pass
    return os.environ.get(key_name, "").strip()


def list_custom_music_files() -> list:
    music_dir = "music"
    if not os.path.isdir(music_dir):
        return []
    valid_exts = (".mp3", ".wav", ".m4a")
    return sorted(
        [f for f in os.listdir(music_dir) if f.lower().endswith(valid_exts)]
    )


def render_live_style_preview(
    aspect_ratio: str,
    highlight_color: str,
    font_style: str,
    handle_text: str,
    watermark_pos: str,
    logo_bytes: bytes | None = None,
) -> Image.Image:
    """Zero-cost local Pillow preview of captions, watermark, and aspect ratio."""
    is_vertical = aspect_ratio.startswith("9:16")
    w, h = (360, 640) if is_vertical else (640, 360)

    img = Image.new("RGB", (w, h), (18, 22, 33))
    draw = ImageDraw.Draw(img)

    # Subtle studio gradient backdrop
    for y in range(h):
        ratio = y / max(h, 1)
        r = int(18 + 26 * ratio)
        g = int(22 + 18 * ratio)
        b = int(38 + 42 * ratio)
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    # Safe-zone guide frame
    margin = 18
    draw.rectangle(
        [margin, margin, w - margin, h - margin],
        outline=(65, 75, 105),
        width=1,
    )

    font_map = {
        "Bold Sans": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "Classic Serif": "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "Monospace Tech": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    }
    font_path = font_map.get(font_style, font_map["Bold Sans"])
    try:
        cap_font = ImageFont.truetype(font_path, 28 if is_vertical else 30)
        wm_font = ImageFont.truetype(font_path, 14)
        tag_font = ImageFont.truetype(font_path, 12)
    except Exception:
        cap_font = ImageFont.load_default()
        wm_font = ImageFont.load_default()
        tag_font = ImageFont.load_default()

    # Aspect badge
    badge_text = "9:16 VERTICAL PREVIEW" if is_vertical else "16:9 WIDESCREEN PREVIEW"
    draw.text((28, h - 36), badge_text, fill=(150, 160, 185), font=tag_font)

    # Watermark / Handle preview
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

    # Optional Logo preview
    if logo_bytes:
        try:
            logo = Image.open(io.BytesIO(logo_bytes)).convert("RGBA")
            logo.thumbnail((54, 54))
            img.paste(logo, (26, 26), logo)
        except Exception:
            pass

    # Hormozi-style two-line caption sample
    line1 = "STOP SCROLLING"
    line2 = "WATCH THIS"
    cy = int(h * 0.56) if is_vertical else int(h * 0.62)

    for idx, (text, color) in enumerate([(line1, "#FFFFFF"), (line2, highlight_color)]):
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
    st.title("ðŸŽ¬ Studio Controls")

    with st.expander("ðŸ”‘ API Keys (Auto-Loaded from Secrets)", expanded=False):
        openai_api_key = st.text_input(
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

    st.subheader("ðŸŽ¨ Brand Kit & Presets")
    preset_names = list(st.session_state["brand_presets"].keys())
    selected_preset = st.selectbox("Load Brand Preset", preset_names)
    active_preset = st.session_state["brand_presets"][selected_preset]

    aspect_ratio = st.radio(
        "Export Aspect Ratio",
        ["9:16 Vertical (Shorts / Reels / TikTok)", "16:9 Horizontal (YouTube Widescreen)"],
        index=0,
    )

    voice_options = {
        "Male - Onyx (Deep & Authoritative)": "onyx",
        "Male - Echo (Warm & Conversational)": "echo",
        "Female - Nova (Energetic & Clear)": "nova",
        "Female - Shimmer (Bright & Expressive)": "shimmer",
    }
    voice_keys = list(voice_options.keys())
    default_voice_idx = next(
        (i for i, k in enumerate(voice_keys) if voice_options[k] == active_preset["voice"]),
        0,
    )
    selected_voice_label = st.selectbox("Voiceover Talent", voice_keys, index=default_voice_idx)
    selected_voice = voice_options[selected_voice_label]

    # Voice Audition Button
    if st.button("ðŸ”Š Preview Selected Voice", use_container_width=True):
        if not openai_key:
            st.error("Enter your OpenAI API key first to preview voices.")
        else:
            with st.spinner("Generating 2-second voice audition..."):
                if selected_voice not in st.session_state["voice_samples"]:
                    st.session_state["voice_samples"][selected_voice] = generate_voice_sample(
                        openai_key=openai_key,
                        voice=selected_voice,
                    )
            st.audio(st.session_state["voice_samples"][selected_voice], format="audio/mp3")

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        highlight_color = st.color_picker(
            "Caption Highlight",
            value=active_preset["highlight_color"],
        )
    with col_c2:
        font_styles = ["Bold Sans", "Classic Serif", "Monospace Tech"]
        font_idx = (
            font_styles.index(active_preset["font_style"])
            if active_preset["font_style"] in font_styles
            else 0
        )
        font_style = st.selectbox("Font Style", font_styles, index=font_idx)

    handle_text = st.text_input("Corner Watermark (@Handle)", value=active_preset["handle"])
    wm_positions = ["Top Right", "Top Left", "Bottom Right", "Bottom Left"]
    wm_idx = (
        wm_positions.index(active_preset["watermark_pos"])
        if active_preset["watermark_pos"] in wm_positions
        else 0
    )
    watermark_pos = st.selectbox("Watermark Position", wm_positions, index=wm_idx)
    uploaded_logo = st.file_uploader("Brand Logo Overlay (PNG/JPG)", type=["png", "jpg", "jpeg"])
    logo_bytes = uploaded_logo.read() if uploaded_logo else None

    with st.expander("ðŸ’¾ Save Current Style as New Preset"):
        new_preset_name = st.text_input("New Preset Name", placeholder="e.g., Finance Gold")
        if st.button("Save Brand Preset", use_container_width=True):
            if new_preset_name.strip():
                st.session_state["brand_presets"][new_preset_name.strip()] = {
                    "voice": selected_voice,
                    "highlight_color": highlight_color,
                    "font_style": font_style,
                    "handle": handle_text,
                    "watermark_pos": watermark_pos,
                }
                st.success(f"Saved '{new_preset_name.strip()}'!")
                st.rerun()

    st.subheader("ðŸŽ¥ Visuals & Stereo Audio")
    broll_mode = st.selectbox(
        "Visual B-Roll Source",
        [
            "Hybrid (Video B-Roll + AI Images)",
            "Stock Video B-Roll Only (Pexels/Pixabay)",
            "Images Only (Ken Burns Zoom)",
        ],
    )
    enable_ken_burns = st.checkbox("Ken Burns Smooth Zoom (Images)", value=True)
    enable_hormozi = st.checkbox("Word-by-Word Hormozi Captions", value=True)
    generate_thumbnail = st.checkbox("Auto-Generate Cover Thumbnail (DALL-E 3)", value=True)

    music_source = st.selectbox(
        "Background Music Source",
        [
            "Built-in Procedural Synth",
            "Custom GitHub Track (music/ folder)",
            "Upload .MP3 Now",
            "None (Voiceover Only)",
        ],
    )
    synth_vibe = "Upbeat Synth"
    custom_music_path = None
    uploaded_music_bytes = None

    if music_source == "Built-in Procedural Synth":
        synth_vibe = st.selectbox("Synth Vibe", ["Upbeat Synth", "Lo-Fi Chill", "Dramatic Pulse"])
    elif music_source == "Custom GitHub Track (music/ folder)":
        repo_tracks = list_custom_music_files()
        if repo_tracks:
            chosen_track = st.selectbox("Select Repo Track", repo_tracks)
            custom_music_path = os.path.join("music", chosen_track)
        else:
            st.info("No .mp3/.wav files found in `music/` folder yet.")
    elif music_source == "Upload .MP3 Now":
        up_audio = st.file_uploader("Upload Background Audio", type=["mp3", "wav", "m4a"])
        if up_audio:
            uploaded_music_bytes = up_audio.read()

    normalize_audio = st.checkbox("Normalize Audio & Music (-14 LUFS)", value=True)
    double_track_stereo = st.checkbox("Double-Track Stereo Widening", value=True)
# ==========================================
# MAIN WORKSPACE: STATUS BAR & TABS
# ==========================================
st.title("🎬 AI Short Video Studio Pro")
st.caption("One prompt → Script, B-Roll, Stereo Voiceover, Hormozi Captions, Cover Thumbnail & Viral Kit.")

# Pre-Flight Readiness & Cost Estimator Bar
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

st.markdown(
    f"{openai_pill}{broll_pill}{serp_pill}{cost_pill}",
    unsafe_allow_html=True,
)

# Shared configuration dictionary passed to video_engine
render_config = {
    "openai_key": openai_key,
    "serpapi_key": serpapi_key,
    "pexels_key": pexels_key,
    "pixabay_key": pixabay_key,
    "aspect_ratio": "9:16" if aspect_ratio.startswith("9:16") else "16:9",
    "voice": selected_voice,
    "highlight_color": highlight_color,
    "font_style": font_style,
    "handle_text": handle_text,
    "watermark_pos": watermark_pos,
    "logo_bytes": logo_bytes,
    "broll_mode": broll_mode,
    "enable_ken_burns": enable_ken_burns,
    "enable_hormozi": enable_hormozi,
    "generate_thumbnail": generate_thumbnail,
    "music_source": music_source,
    "synth_vibe": synth_vibe,
    "custom_music_path": custom_music_path,
    "uploaded_music_bytes": uploaded_music_bytes,
    "normalize_audio": normalize_audio,
    "double_track_stereo": double_track_stereo,
}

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
                if not openai_key:
                    st.error("Please enter your OpenAI API Key in the sidebar.")
                elif not prompt_input.strip():
                    st.warning("Please enter a topic prompt first.")
                else:
                    progress_bar = st.progress(0, text="Writing viral script & scene plan...")
                    try:
                        plan = generate_script_and_metadata(
                            openai_key=openai_key,
                            topic=prompt_input.strip(),
                            aspect_ratio=render_config["aspect_ratio"],
                        )
                        progress_bar.progress(25, text="Rendering visuals, voiceover & stereo mix...")
                        result = render_video_from_plan(
                            plan=plan,
                            config=render_config,
                            progress_callback=lambda pct, msg: progress_bar.progress(
                                min(25 + int(pct * 0.75), 100), text=msg
                            ),
                        )
                        progress_bar.progress(100, text="Render complete!")
                        st.session_state["active_result"] = result
                        st.session_state["render_history"].insert(0, result)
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
                            st.session_state["storyboard_plan"] = generate_script_and_metadata(
                                openai_key=openai_key,
                                topic=prompt_input.strip(),
                                aspect_ratio=render_config["aspect_ratio"],
                            )
                        except Exception as exc:
                            st.error(f"Could not generate storyboard: {exc}")

            if st.session_state["storyboard_plan"] is not None:
                plan = st.session_state["storyboard_plan"]
                st.markdown("### 🎞️ Editable Scene Storyboard")
                plan["hook_title"] = st.text_input("Cover Thumbnail Headline", value=plan.get("hook_title", ""))

                for idx, scene in enumerate(plan.get("scenes", [])):
                    with st.container():
                        st.markdown(f"**Scene {idx + 1}**")
                        sc_col1, sc_col2 = st.columns([1.4, 1.0])
                        with sc_col1:
                            scene["narration"] = st.text_area(
                                f"Voiceover Line #{idx + 1}",
                                value=scene.get("narration", ""),
                                height=72,
                                key=f"narr_{idx}",
                            )
                        with sc_col2:
                            scene["visual_query"] = st.text_input(
                                f"B-Roll / Image Query #{idx + 1}",
                                value=scene.get("visual_query", ""),
                                key=f"vis_{idx}",
                            )

                if st.button("🎬 Step 2: Render Approved Storyboard", type="primary", use_container_width=True):
                    progress_bar = st.progress(0, text="Starting final render...")
                    try:
                        result = render_video_from_plan(
                            plan=plan,
                            config=render_config,
                            progress_callback=lambda pct, msg: progress_bar.progress(pct, text=msg),
                        )
                        progress_bar.progress(100, text="Render complete!")
                        st.session_state["active_result"] = result
                        st.session_state["render_history"].insert(0, result)
                    except Exception as exc:
                        st.error(f"Render failed: {exc}")

    with col_preview:
        st.markdown("#### 👁️ Live Brand & Caption Preview")
        preview_img = render_live_style_preview(
            aspect_ratio=render_config["aspect_ratio"],
            highlight_color=highlight_color,
            font_style=font_style,
            handle_text=handle_text,
            watermark_pos=watermark_pos,
            logo_bytes=logo_bytes,
        )
        st.image(preview_img, use_container_width=True)
        st.caption("Instant zero-cost preview of your active font, highlight color, and watermark.")

    # Display Latest Completed Result
    if st.session_state["active_result"]:
        res = st.session_state["active_result"]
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
            )

        with out_c2:
            if res.get("thumbnail_bytes"):
                st.markdown("**Auto-Generated Cover Thumbnail**")
                st.image(res["thumbnail_bytes"], use_container_width=True)
                st.download_button(
                    "⬇️ Download Cover Thumbnail (.PNG)",
                    data=res["thumbnail_bytes"],
                    file_name=res["thumbnail_filename"],
                    mime="image/png",
                    use_container_width=True,
                )

        with out_c3:
            st.markdown("**🔥 One-Click Viral Hook & Hashtag Kit**")
            hooks = res.get("viral_hooks", [])
            if hooks:
                st.text_area("Scroll-Stopping Title Ideas", value="\n".join(f"• {h}" for h in hooks), height=110)
            st.text_area("Post Description", value=res.get("description", ""), height=95)
            st.code(res.get("hashtags", ""), language="text")


# ==========================================
# TAB 2: BATCH VIDEO GENERATOR
# ==========================================
with tab_batch:
    st.subheader("⚡ Batch Video Generator (Up to 5 Videos in One Run)")
    st.write("Enter one video prompt per line. All videos will use your active Brand Kit, Voice, and Stereo settings.")

    batch_text = st.text_area(
        "Batch Prompts (1 per line, max 5)",
        placeholder=(
            "3 daily habits that double your focus\n"
            "Why deep-sea creatures glow in the dark\n"
            "The 5-minute rule that cures procrastination"
        ),
        height=150,
    )

    if st.button("🚀 Generate All Batch Videos (.ZIP)", type="primary"):
        prompts = [line.strip() for line in batch_text.splitlines() if line.strip()][:5]
        if not openai_key:
            st.error("Please enter your OpenAI API Key in the sidebar.")
        elif not prompts:
            st.warning("Enter at least one prompt line above.")
        else:
            zip_buffer = io.BytesIO()
            overall_bar = st.progress(0, text=f"Starting batch of {len(prompts)} videos...")
            batch_results = []

            try:
                with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
                    for idx, item_prompt in enumerate(prompts):
                        overall_bar.progress(
                            int((idx / len(prompts)) * 100),
                            text=f"Generating video {idx + 1} of {len(prompts)}: {item_prompt[:42]}...",
                        )
                        plan = generate_script_and_metadata(
                            openai_key=openai_key,
                            topic=item_prompt,
                            aspect_ratio=render_config["aspect_ratio"],
                        )
                        res = render_video_from_plan(plan=plan, config=render_config)
                        batch_results.append(res)
                        st.session_state["render_history"].insert(0, res)

                        folder_prefix = f"video_{idx + 1:02d}"
                        zf.writestr(f"{folder_prefix}/{res['video_filename']}", res["video_bytes"])
                        if res.get("thumbnail_bytes"):
                            zf.writestr(f"{folder_prefix}/{res['thumbnail_filename']}", res["thumbnail_bytes"])
                        meta_txt = (
                            f"PROMPT: {item_prompt}\n\n"
                            f"HOOKS:\n" + "\n".join(res.get("viral_hooks", [])) + "\n\n"
                            f"DESCRIPTION:\n{res.get('description', '')}\n\n"
                            f"HASHTAGS:\n{res.get('hashtags', '')}\n"
                        )
                        zf.writestr(f"{folder_prefix}/viral_post_kit.txt", meta_txt)

                overall_bar.progress(100, text="Batch complete!")
                st.success(f"Successfully generated {len(batch_results)} videos!")
                st.download_button(
                    "📦 Download Complete Batch Bundle (.ZIP)",
                    data=zip_buffer.getvalue(),
                    file_name=f"shorts_batch_{datetime.now().strftime('%Y%m%d_%H%M')}.zip",
                    mime="application/zip",
                    type="primary",
                )
            except Exception as exc:
                st.error(f"Batch run stopped due to error: {exc}")


# ==========================================
# TAB 3: SESSION PRODUCTION GALLERY
# ==========================================
with tab_gallery:
    st.subheader("🗂️ Recent Renders in This Session")
    history = st.session_state["render_history"]
    if not history:
        st.info("No videos rendered yet in this session. Generate a video in Tab 1 or Tab 2 to populate your gallery.")
    else:
        cols = st.columns(3, gap="medium")
        for idx, item in enumerate(history):
            with cols[idx % 3]:
                st.markdown(f"**{item.get('title', f'Render #{idx + 1}')}**")
                st.caption(f"Aspect: {item.get('aspect_ratio', '9:16')} • Created: {item.get('timestamp', '')}")
                st.video(item["video_bytes"])
                st.download_button(
                    "⬇️ Download MP4",
                    data=item["video_bytes"],
                    file_name=item["video_filename"],
                    mime="video/mp4",
                    key=f"hist_dl_{idx}",
                    use_container_width=True,
                )
