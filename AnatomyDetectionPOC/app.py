"""Streamlit entry point for the local fetal ultrasound anatomy/plane POC."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from models.base_classifier import ModelAssetsMissingError
from models.model_registry import available_model_ids, create_classifier, display_name
from services.image_loader import available_sample_paths, load_image_from_bytes, load_image_from_path
from services.inference_service import InferenceResult, InferenceService


PROJECT_ROOT = Path(__file__).resolve().parent


st.set_page_config(page_title="Fetal Ultrasound Anatomy POC", page_icon="◌", layout="wide")
st.markdown(
    """
    <style>
      .block-container { max-width: 1180px; padding-top: 2rem; }
      [data-testid="stMetricValue"] { font-size: 1.35rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False, max_entries=1)
def get_classifier(model_id: str):
    """Keep checkpoint conversion/model allocation out of normal Streamlit reruns."""

    return create_classifier(model_id)


def render_result(result: InferenceResult) -> None:
    anatomy, plane, score, latency = st.columns(4)
    anatomy.metric("Detected anatomy", result.anatomy or "Uncertain / unsupported")
    plane.metric("Standard plane", result.standard_plane or "Not reported")
    score.metric("Top model score", f"{result.prediction_score:.1%}" if result.prediction_score is not None else "Not available")
    latency.metric("Inference time", f"{result.inference_time_ms:.0f} ms")
    st.caption(f"Execution device: `{result.device}`")

    st.subheader("Top predictions")
    st.dataframe(
        [{"Model class": item.label, "Score": f"{item.score:.1%}" if item.score is not None else "Not available"} for item in result.top_predictions],
        hide_index=True,
        use_container_width=True,
    )
    if result.plane_predictions:
        st.caption("Brain subplane prompt matches (a separate three-choice ranking)")
        st.dataframe(
            [{"Brain subplane": item.label, "Score": f"{item.score:.1%}"} for item in result.plane_predictions],
            hide_index=True,
            use_container_width=True,
        )

    st.subheader("Potential measurements")
    if result.recommended_measurements:
        for measurement in result.recommended_measurements:
            st.markdown(f"- {measurement}")
    else:
        st.caption("None suggested. This POC only recommends configured anatomy/plane pairs.")

    for warning in result.warnings:
        st.warning(warning, icon="⚠️")

    info = result.model_information
    with st.expander("Model information and scope"):
        st.markdown(
            f"**Architecture:** {info['architecture']}  \n"
            f"**Weights:** {info['weights']}  \n"
            f"**License:** {info['license']}  \n"
            f"**Input:** {info['input']}"
        )
        st.markdown("**Output classes or prompt choices:** " + ", ".join(f"`{item}`" for item in info["supported_classes"]))
        st.markdown("**Limitations:**")
        for limitation in info["limitations"]:
            st.markdown(f"- {limitation}")


def main() -> None:
    st.title("Fetal Ultrasound Anatomy & Standard-Plane POC")
    st.caption("Local inference only · PNG/JPEG · research demonstration, not a clinical device")

    with st.sidebar:
        st.header("Analysis setup")
        model_id = st.selectbox(
            "AI model",
            available_model_ids(),
            format_func=display_name,
            help="More adapters can be registered without changing this user interface.",
        )
        source = st.radio("Image source", ("Upload image", "Reference sample"))
        st.divider()
        st.caption("DICOM, segmentation, landmarks, calipers, and physical measurements are intentionally out of scope.")

    image = None
    image_name = None
    if source == "Upload image":
        upload = st.file_uploader("Upload a fetal ultrasound image", type=["png", "jpg", "jpeg"])
        if upload is not None:
            try:
                image = load_image_from_bytes(upload.getvalue(), upload.name)
                image_name = upload.name
            except ValueError as error:
                st.error(str(error))
    else:
        sample_paths = available_sample_paths(PROJECT_ROOT / "samples")
        if not sample_paths:
            st.info(
                "No local reference images found. Run `./.venv/bin/python scripts/download_sononet_assets.py --samples` "
                "to fetch the official SonoNet examples, or upload your own image."
            )
        else:
            selected_path = st.selectbox("Reference image", sample_paths, format_func=lambda path: path.name)
            image = load_image_from_path(selected_path)
            image_name = selected_path.name

    image_column, result_column = st.columns((1, 1.25), gap="large")
    with image_column:
        st.subheader("Original image")
        if image is None:
            st.info("Choose an image to preview it here.")
        else:
            st.image(image, caption=image_name, use_container_width=True)
    with result_column:
        st.subheader("Analysis")
        analyze_clicked = st.button("Analyze image", type="primary", disabled=image is None, use_container_width=True)
        if analyze_clicked and image is not None:
            try:
                classifier = get_classifier(model_id)
                with st.spinner("Running local model inference…"):
                    result = InferenceService().analyze(classifier, image)
                render_result(result)
            except ModelAssetsMissingError as error:
                st.error(str(error))
            except (ValueError, RuntimeError) as error:
                st.error(f"Analysis could not complete: {error}")

    st.divider()
    st.subheader("Compare models on the same image")
    st.caption("Each model uses its own labels and preprocessing. Scores are not comparable between models.")
    comparison_models = st.multiselect("Models to compare", available_model_ids(), default=["sononet16", "fetalclip", "qwen3_vl_2b"], format_func=display_name)
    if st.button("Compare selected models", disabled=image is None or len(comparison_models) < 2):
        for comparison_model in comparison_models:
            st.markdown(f"### {display_name(comparison_model)}")
            try:
                with st.spinner("Running local inference…"):
                    result = InferenceService().analyze(get_classifier(comparison_model), image)
                render_result(result)
            except (ModelAssetsMissingError, ValueError, RuntimeError) as error:
                st.error(f"Analysis could not complete: {error}")


if __name__ == "__main__":
    main()
