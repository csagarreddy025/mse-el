"""
Phase 21: X/Twitter "Lights Out" Dark-Mode Industrial Inspection Dashboard
------------------------------------------------------------------------
3-panel, single-screen (100vh), no-scroll UI with 3 states:
  1. Empty    -> neat placeholders in all 3 rectangles
  2. ACCEPTED -> full 3-panel results + green Accepted chip
  3. REJECTED -> red Rejected chip + reason + hint; NO label, NO probs, NO Grad-CAM

Run with:
    streamlit run app.py
"""

from hashlib import sha256
from html import escape
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

from src.gradcam import blend_overlay
from src.pipeline import ModelAssetsError, analyze, load_model_and_gate
from src.preprocess import MODEL_NAME

CLASS_COLORS = {
    "Crazing": "#1D9BF0",
    "Inclusion": "#00BA7C",
    "Patches": "#794BC4",
    "Pitted Surface": "#F91880",
    "Rolled-in Scale": "#FF7A00",
    "Scratches": "#FFD400",
}


@st.cache_resource
def load_resources():
    return load_model_and_gate()


def inject_x_dark_css():
    """Inject X/Twitter Lights Out dark-mode 100vh no-scroll CSS."""
    st.markdown(
        """
        <style>
        :root {
            --bg: #000000;
            --surface: #16181C;
            --border: #2F3336;
            --text: #E7E9EA;
            --muted: #8B98A5;
            --blue: #1D9BF0;
            --green: #00BA7C;
            --red: #F4212E;
            --amber: #FFD400;
        }

        #MainMenu, header, footer { visibility: hidden; height: 0; }
        html, body, [data-testid="stAppViewContainer"] {
            overflow: hidden !important;
            height: 100vh !important;
            background-color: var(--bg) !important;
            font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif !important;
            color: var(--text) !important;
        }
        .block-container {
            padding: 0.65rem 1.2rem 0.45rem 1.2rem !important;
            max-width: 100% !important;
        }
        .topbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.6rem;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid var(--border);
        }
        .topbar-left {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            font-size: 1.08rem;
            font-weight: 700;
            color: var(--text);
        }
        .status-chips {
            display: flex;
            gap: 0.45rem;
        }
        .chip {
            background: var(--surface);
            color: var(--text);
            border: 1px solid var(--border);
            padding: 0.22rem 0.7rem;
            border-radius: 9999px;
            font-size: 0.73rem;
            font-weight: 600;
        }
        .chip-blue {
            background: var(--blue);
            color: #FFFFFF;
            padding: 0.25rem 0.85rem;
            border-radius: 9999px;
            font-size: 0.82rem;
            font-weight: 700;
            display: inline-block;
        }
        .chip-green {
            background: rgba(0, 186, 124, 0.16);
            color: var(--green);
            border: 1px solid var(--green);
            padding: 0.2rem 0.65rem;
            border-radius: 9999px;
            font-size: 0.72rem;
            font-weight: 700;
            display: inline-block;
        }
        .chip-red {
            background: rgba(244, 33, 46, 0.16);
            color: var(--red);
            border: 1px solid var(--red);
            padding: 0.2rem 0.65rem;
            border-radius: 9999px;
            font-size: 0.72rem;
            font-weight: 700;
            display: inline-block;
        }
        .chip-amber {
            background: rgba(255, 212, 0, 0.14);
            color: var(--amber);
            border: 1px solid var(--amber);
            padding: 0.2rem 0.65rem;
            border-radius: 9999px;
            font-size: 0.72rem;
            font-weight: 600;
            display: inline-block;
            margin-top: 0.2rem;
        }
        div[data-testid="column"] > div {
            background: var(--bg);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 14px 16px;
            height: 85vh;
            overflow: hidden;
        }
        .panel-header {
            font-size: 0.92rem;
            font-weight: 700;
            color: var(--text);
            padding-bottom: 0.45rem;
            margin-bottom: 0.55rem;
            border-bottom: 1px solid var(--border);
        }
        .big-metric {
            font-size: 1.9rem;
            font-weight: 800;
            color: var(--text);
            line-height: 1.05;
        }
        .big-metric-unit {
            font-size: 0.78rem;
            color: var(--muted);
        }
        .placeholder-box {
            border: 1px dashed var(--border);
            border-radius: 12px;
            height: 56vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            color: var(--muted);
            font-size: 0.85rem;
            text-align: center;
            padding: 1rem;
            background: var(--surface);
        }
        .legend-bar {
            height: 8px;
            border-radius: 9999px;
            background: linear-gradient(to right, #00008b, #00ffff, #00ff00, #ffff00, #ff0000);
            margin: 0.3rem 0 0.15rem 0;
        }
        .legend-labels {
            display: flex;
            justify-content: space-between;
            font-size: 0.7rem;
            color: var(--muted);
        }
        .bar-row {
            margin-bottom: 0.4rem;
        }
        .bar-label-row {
            display: flex;
            justify-content: space-between;
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--text);
            margin-bottom: 0.14rem;
        }
        .bar-track {
            width: 100%;
            height: 8px;
            background: var(--surface);
            border-radius: 9999px;
            overflow: hidden;
        }
        .bar-fill {
            height: 100%;
            border-radius: 9999px;
        }
        .muted-caption {
            font-size: 0.7rem;
            color: var(--muted);
            margin-top: 0.3rem;
            margin-bottom: 0.3rem;
        }
        [data-testid="stFileUploader"] section {
            background-color: var(--surface) !important;
            border: 1px dashed var(--border) !important;
            border-radius: 12px !important;
            padding: 0.45rem 0.75rem !important;
        }
        [data-testid="stFileUploader"] section small {
            color: var(--muted) !important;
        }
        [data-testid="stImage"] img {
            max-height: 36vh !important;
            width: auto !important;
            object-fit: contain !important;
            margin: 0 auto;
            display: block;
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def make_donut_chart(probs: np.ndarray, class_names: list[str]):
    """Create a compact black-background donut chart with non-overlapping legend."""
    sorted_idx = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_idx] * 100.0
    sorted_names = [class_names[i] for i in sorted_idx]
    colors = [CLASS_COLORS.get(name, "#5B7083") for name in sorted_names]

    fig, ax = plt.subplots(figsize=(3.8, 2.0), dpi=130)
    fig.patch.set_facecolor("#000000")
    ax.set_facecolor("#000000")

    wedges, _ = ax.pie(
        sorted_probs,
        colors=colors,
        startangle=90,
        wedgeprops={"width": 0.42, "edgecolor": "#000000", "linewidth": 1.5},
    )
    ax.axis("equal")
    legend_labels = [f"{n} ({p:.1f}%)" for n, p in zip(sorted_names, sorted_probs)]
    ax.legend(
        wedges,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(0.95, 0.5),
        fontsize=7.2,
        frameon=False,
        labelcolor="#E7E9EA",
    )
    plt.tight_layout(pad=0.15)
    return fig


def main():
    st.set_page_config(
        page_title="Metal Surface Defect Inspector",
        page_icon="⚡",
        layout="wide",
    )
    inject_x_dark_css()

    try:
        model, feat_model, gate, class_names = load_resources()
    except ModelAssetsError as exc:
        st.error(str(exc))
        return

    # Custom geometric SVG mark + title + status chips
    svg_logo = (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
        'xmlns="http://www.w3.org/2000/svg">'
        '<rect x="2" y="2" width="20" height="20" rx="5" stroke="#1D9BF0" stroke-width="2"/>'
        '<path d="M7 7L17 17M17 7L7 17" stroke="#E7E9EA" stroke-width="2" stroke-linecap="round"/>'
        '</svg>'
    )
    st.markdown(
        f'<div class="topbar">'
        f'  <div class="topbar-left">{svg_logo}<span>Metal Surface Defect Inspector</span></div>'
        f'  <div class="status-chips">'
        f'    <span class="chip">{MODEL_NAME}</span>'
        f'    <span class="chip">Grayscale: ON</span>'
        f'    <span class="chip">Gate: ON</span>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1, 1, 1.08], gap="small")

    # ---------------- RECTANGLE 1: INPUT ----------------
    with col1:
        st.markdown('<div class="panel-header">Input</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload JPG, PNG, or BMP",
            type=["jpg", "jpeg", "png", "bmp"],
            label_visibility="collapsed",
        )

        result = None

        if uploaded_file is not None:
            payload = uploaded_file.getvalue()
            cache_key = (id(model), sha256(payload).digest())
            inspection = st.session_state.get("last_inspection")
            if inspection is None or inspection[0] != cache_key:
                st.session_state.pop("last_inspection", None)
                inspection = None
                try:
                    with Image.open(BytesIO(payload)) as image:
                        image.load()
                        original_size = image.size
                        preview = image.convert("RGB")
                        preview.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
                        result = analyze(image, model, feat_model, gate, class_names)
                except (OSError, Image.DecompressionBombError) as exc:
                    st.error(f"Invalid or corrupt image: {exc}")
                else:
                    inspection = (cache_key, preview, original_size, result)
                    st.session_state["last_inspection"] = inspection

            if inspection is not None:
                _, preview, (orig_w, orig_h), result = inspection
                st.image(preview, use_container_width=True)
                filename = escape(uploaded_file.name)
                if result["status"] == "REJECTED":
                    st.markdown(
                        f'<span class="chip-red">Rejected</span> '
                        f'<span class="chip">{filename} ({orig_w}×{orig_h})</span>',
                        unsafe_allow_html=True,
                    )
                else:
                    sub_l, sub_r = st.columns([1.8, 1])
                    with sub_l:
                        st.markdown(
                            f'<span class="chip-green">Accepted</span> '
                            f'<span class="chip">{filename}</span> '
                            f'<span class="chip">{orig_w}×{orig_h}</span>',
                            unsafe_allow_html=True,
                        )
                    with sub_r:
                        st.image(result["gray"], caption="Grayscale 224×224", width=68)
        else:
            st.session_state.pop("last_inspection", None)
            st.markdown(
                '<div class="placeholder-box">Drag & drop a JPG, PNG, or BMP image above</div>',
                unsafe_allow_html=True,
            )

    # ---------------- RECTANGLE 2: GRAD-CAM ----------------
    with col2:
        st.markdown('<div class="panel-header">Grad-CAM</div>', unsafe_allow_html=True)
        if result is None:
            st.markdown(
                '<div class="placeholder-box">Grad-CAM heatmap will appear here</div>',
                unsafe_allow_html=True,
            )
        elif result["status"] == "REJECTED":
            score_txt = (
                f"Gate distance: {result['gate_score']} (threshold: {result['threshold']})"
                if result["gate_score"] is not None
                else "Failed input validity check"
            )
            st.markdown(
                f'<div class="placeholder-box">'
                f'<div style="font-weight:700;color:#F4212E;font-size:1rem;margin-bottom:0.35rem;">Image Rejected</div>'
                f'<div style="color:#E7E9EA;margin-bottom:0.4rem;">{result["reason"]}</div>'
                f'<div style="font-size:0.75rem;color:#8B98A5;">{score_txt}</div>'
                f'<div style="font-size:0.78rem;color:#8B98A5;margin-top:0.55rem;">'
                f'Upload a close-up photo of a metal surface with a visible defect.</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            heatmap = result["heatmap_rgb"]
            if heatmap is None:
                st.info("Heatmap unavailable for this prediction.")
            else:
                alpha = st.slider("Overlay opacity", 0.1, 0.8, 0.4, 0.05, label_visibility="collapsed")
                st.image(blend_overlay(result["gray"], heatmap, alpha), use_container_width=True)
            st.markdown(
                f'<div style="display:flex;align-items:baseline;justify-content:space-between;margin-top:0.2rem;">'
                f'  <div><span class="big-metric">{result["confidence"]:.2f} %</span> '
                f'       <span class="big-metric-unit">confidence</span></div>'
                f'  <span class="chip-blue">{result["pred_class"]}</span>'
                f'</div>'
                f'<div style="font-size:0.72rem;color:#8B98A5;margin-top:0.15rem;">'
                f'Gate score: {result["gate_score"]} / {result["threshold"]}</div>',
                unsafe_allow_html=True,
            )
            if result["low_confidence"]:
                st.markdown(
                    '<span class="chip-amber">Low-confidence result</span>',
                    unsafe_allow_html=True,
                )
            if heatmap is not None:
                st.markdown(
                    '<div class="legend-bar"></div>'
                    '<div class="legend-labels"><span>Low influence</span><span>High influence</span></div>',
                    unsafe_allow_html=True,
                )

    # ---------------- RECTANGLE 3: CLASS PROBABILITIES ----------------
    with col3:
        st.markdown('<div class="panel-header">Class Probabilities</div>', unsafe_allow_html=True)
        if result is None:
            st.markdown(
                '<div class="placeholder-box">Class probabilities will appear here</div>',
                unsafe_allow_html=True,
            )
        elif result["status"] == "REJECTED":
            st.markdown(
                '<div class="placeholder-box">'
                '<div style="font-weight:700;color:#E7E9EA;font-size:1rem;margin-bottom:0.35rem;">Analysis Blocked</div>'
                '<div style="color:#8B98A5;">No class label or probabilities are shown for rejected images.</div>'
                '<div style="font-size:0.78rem;color:#8B98A5;margin-top:0.55rem;">'
                'Upload a close-up photo of a metal surface with a visible defect.</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            probs = result["probs"]
            sorted_idx = np.argsort(probs)[::-1]
            bars_html = ""
            for rank, idx in enumerate(sorted_idx):
                cls_name = class_names[idx]
                pct = float(probs[idx]) * 100.0
                bar_color = "#1D9BF0" if rank == 0 else "#5B7083"
                bars_html += (
                    f'<div class="bar-row">'
                    f'  <div class="bar-label-row"><span>{cls_name}</span><span>{pct:.2f}%</span></div>'
                    f'  <div class="bar-track"><div class="bar-fill" style="width:{pct:.2f}%;background:{bar_color};"></div></div>'
                    f'</div>'
                )
            st.markdown(bars_html, unsafe_allow_html=True)
            st.markdown(
                '<div class="muted-caption">Softmax output; sums to 100%. Confidence is not a guarantee.</div>',
                unsafe_allow_html=True,
            )
            fig = make_donut_chart(probs, class_names)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)


if __name__ == "__main__":
    main()
