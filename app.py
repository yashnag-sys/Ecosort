
from pathlib import Path
import tempfile
import math

import streamlit as st
from PIL import Image, UnidentifiedImageError
from teachable_machine import TeachableMachine


# --------------------------------------------------
# 1. PROJECT FILE LOCATIONS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "keras_model.h5"
LABELS_PATH = PROJECT_DIR / "labels.txt"

EXPECTED_LABELS = ["Metal", "Organic", "Paper", "plastic"]

DISPOSAL_GUIDE = {
    "metal": (
        "Empty and rinse metal cans or containers. "
        "Place them with recyclable metal waste."
    ),
    "organic": (
        "Place fruit and vegetable scraps in the wet-waste bin "
        "or a suitable compost system."
    ),
    "paper": (
        "Keep paper clean and dry. Flatten cardboard boxes "
        "and place them with dry paper recyclables."
    ),
    "plastic": (
        "Rinse the item, let it dry, and place it in the "
        "designated dry recyclable-plastic collection."
    ),
}


# --------------------------------------------------
# 2. VALIDATE LABELS
# --------------------------------------------------

def read_and_validate_labels(path: Path) -> list[str]:

    try:
        raw_lines = path.read_text(
            encoding="utf-8-sig"
        ).splitlines()

    except OSError as exc:
        raise RuntimeError(
            f"Could not read labels.txt: {exc}"
        ) from exc

    labels = []

    for line in raw_lines:
        line = line.strip()

        if not line:
            continue

        parts = line.split(maxsplit=1)

        if len(parts) != 2 or not parts[0].isdigit():
            raise RuntimeError(
                f"Invalid label line: {line!r}. "
                "Expected format like '0 Metal'."
            )

        index = int(parts[0])
        label = parts[1].strip()

        if index != len(labels):
            raise RuntimeError(
                f"Incorrect label numbering. Expected "
                f"{len(labels)}, but found {index}."
            )

        labels.append(label)

    if [label.casefold() for label in labels] != [
        label.casefold() for label in EXPECTED_LABELS
    ]:
        raise RuntimeError(
            "Your labels.txt must contain these classes "
            "in this exact order:\n"
            "0 Metal\n"
            "1 Organic\n"
            "2 Paper\n"
            "3 plastic"
        )

    return labels


# --------------------------------------------------
# 3. LOAD AI MODEL
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading EcoSort AI model...")

def load_model(
    model_path: str,
    labels_path: str,
    model_modified: int,
    labels_modified: int
):

    return TeachableMachine(
        model_path=model_path,
        labels_file_path=labels_path
    )


# --------------------------------------------------
# 4. FIND DISPOSAL SUGGESTION
# --------------------------------------------------

def get_guide(label: str):

    key = label.strip().casefold()

    guide = DISPOSAL_GUIDE.get(key)

    if guide is None:
        return None, "No disposal guide is available."

    return key.title(), guide


# --------------------------------------------------
# 5. READ MODEL PREDICTION
# --------------------------------------------------

def clean_prediction_label(raw_label: str):

    raw_label = str(raw_label).strip()

    parts = raw_label.split(maxsplit=1)

    # Handle labels such as "0 Metal".
    if len(parts) == 2 and parts[0].isdigit():
        return parts[1].strip()

    # Also handle labels such as "Metal".
    return raw_label


# --------------------------------------------------
# 6. STREAMLIT PAGE
# --------------------------------------------------

st.set_page_config(
    page_title="EcoSort – Waste Classification",
    page_icon="♻️",
    layout="centered"
)

st.title("♻️ EcoSort")

st.subheader(
    "AI-Powered Waste Classification & Disposal Guide"
)

st.write(
    "Upload a clear image containing one waste item. "
    "EcoSort will identify its category and suggest "
    "a suitable disposal method."
)


# --------------------------------------------------
# 7. CHECK REQUIRED FILES
# --------------------------------------------------

if not MODEL_PATH.is_file():
    st.error("AI model file is missing: keras_model.h5")
    st.info("Place keras_model.h5 in the same folder as app.py.")
    st.stop()

if MODEL_PATH.stat().st_size == 0:
    st.error("The AI model file is empty.")
    st.stop()

if not LABELS_PATH.is_file():
    st.error("Labels file is missing: labels.txt")
    st.info("Place labels.txt in the same folder as app.py.")
    st.stop()


# --------------------------------------------------
# 8. INITIALISE MODEL
# --------------------------------------------------

try:

    class_labels = read_and_validate_labels(LABELS_PATH)

    model = load_model(
        str(MODEL_PATH),
        str(LABELS_PATH),
        MODEL_PATH.stat().st_mtime_ns,
        LABELS_PATH.stat().st_mtime_ns
    )

except Exception as exc:

    st.error("EcoSort could not initialise the AI model.")

    st.caption(
        f"Technical detail: {type(exc).__name__}: {exc}"
    )

    st.info(
        "Check that keras_model.h5 and labels.txt "
        "are from the same Teachable Machine export, "
        "and that teachable-machine 1.3.3 is installed."
    )

    st.stop()


st.success("AI model loaded successfully!")


# --------------------------------------------------
# 9. IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a waste image",
    type=["jpg", "jpeg", "png"],
    help="Upload a clear image with one main waste item."
)


if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file)

        image.verify()

        uploaded_file.seek(0)

        image = Image.open(uploaded_file).convert("RGB")

    except (UnidentifiedImageError, OSError, ValueError):

        st.error(
            "Invalid image. Please upload a working JPG or PNG."
        )

        st.stop()

    st.image(
        image,
        caption="Uploaded waste image",
        use_container_width=True
    )


    # --------------------------------------------------
    # 10. CLASSIFY WASTE
    # --------------------------------------------------

    if st.button(
        "Classify Waste",
        type="primary",
        use_container_width=True
    ):

        temp_path = None

        try:

            # Create a temporary image file.
            with tempfile.NamedTemporaryFile(
                suffix=".jpg",
                delete=False
            ) as temp:

                temp_path = temp.name

            # Save image after closing the temporary file.
            image.save(
                temp_path,
                format="JPEG",
                quality=95
            )

            # Get prediction from Teachable Machine.
            result = model.classify_image(temp_path)

            if not isinstance(result, dict):
                raise RuntimeError(
                    "Unexpected prediction result from the model."
                )

            if (
                "class_name" not in result
                or "class_confidence" not in result
            ):
                raise RuntimeError(
                    "Prediction is missing required information."
                )

            predicted_label = clean_prediction_label(
                result["class_name"]
            )

            confidence = float(result["class_confidence"])

            if not math.isfinite(confidence):
                raise RuntimeError(
                    "The model returned an invalid confidence value."
                )

            if not 0.0 <= confidence <= 1.0:
                raise RuntimeError(
                    "Confidence must be between 0 and 1."
                )

            # Match prediction with original labels.
            matching_label = next(
                (
                    label
                    for label in class_labels
                    if label.casefold() == predicted_label.casefold()
                ),
                None
            )

            if matching_label is None:
                raise RuntimeError(
                    f"Unknown predicted category: {predicted_label}"
                )

            # Display result.
            st.success(
                f"Predicted category: {matching_label.title()}"
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence * 100:.2f}%"
            )

            st.progress(confidence)

            if confidence < 0.60:

                st.warning(
                    "The prediction has low confidence. "
                    "Try another clear image with better lighting."
                )

            # Display disposal guide.
            category, guide = get_guide(matching_label)

            st.markdown("### Disposal Suggestion")

            if category:
                st.markdown(
                    f"**{category} waste:** {guide}"
                )
            else:
                st.info(guide)

            st.caption(
                "AI predictions are estimates. "
                "Follow your local waste-management guidelines."
            )

        except Exception as exc:

            st.error(
                "Waste classification could not be completed."
            )

            st.caption(
                f"Technical detail: {type(exc).__name__}: {exc}"
            )

            st.info(
                "Try another image. If the issue continues, "
                "check the model and labels files."
            )

        finally:

            if temp_path:

                try:
                    Path(temp_path).unlink(missing_ok=True)

                except OSError:
                    pass


# --------------------------------------------------
# 11. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "EcoSort | AI-Powered Waste Classification Prototype"
)

