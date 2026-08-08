from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import os
import cv2
import base64
from io import BytesIO


# =============================================================================
# Flask Application
# =============================================================================

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

@app.errorhandler(413)
def request_entity_too_large(error):

    return jsonify({
        "error": "Image is too large. Maximum size is 10 MB."
    }), 413


# =============================================================================
# Configuration
# =============================================================================

MODEL_PATH = os.path.join(
    "model",
    "EfficientNetB0_PlantDoc_finetuned_best.keras"
)

CLASSES_PATH = os.path.join(
    "model",
    "classes.json"
)

IMAGE_SIZE = (224, 224)

ALLOWED_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "webp"
}


# =============================================================================
# Load Model
# =============================================================================

print("=" * 60)
print("Loading Plant Disease Detection Model")
print("=" * 60)

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# =============================================================================
# Load Class Names
# =============================================================================

with open(
    CLASSES_PATH,
    "r"
) as file:

    CLASS_NAMES = json.load(file)


print(
    "Number of classes:",
    len(CLASS_NAMES)
)


# =============================================================================
# Find Grad-CAM Target Layer
# =============================================================================

efficientnet = model.get_layer(
    "efficientnetb0"
)


conv_layers = [
    layer
    for layer in efficientnet.layers
    if isinstance(
        layer,
        tf.keras.layers.Conv2D
    )
]


target_layer = conv_layers[-1]


print(
    "Grad-CAM target layer:",
    target_layer.name
)

print(
    "Grad-CAM target output:",
    target_layer.output.shape
)


# =============================================================================
# Grad-CAM Backbone Model
# =============================================================================

grad_model = tf.keras.models.Model(
    inputs=efficientnet.input,
    outputs=[
        target_layer.output,
        efficientnet.output
    ]
)


# =============================================================================
# Allowed File Extension
# =============================================================================

def allowed_file(filename):

    return (
        "." in filename
        and
        filename.rsplit(
            ".",
            1
        )[1].lower()
        in ALLOWED_EXTENSIONS
    )


# =============================================================================
# Image Preprocessing
# =============================================================================

def preprocess_image(image):

    """
    IMPORTANT:

    The EfficientNetB0 model already contains:
        Rescaling
        Normalization
        Rescaling

    Therefore we DO NOT divide the image by 255 here.
    """

    image = image.convert(
        "RGB"
    )

    image = image.resize(
        IMAGE_SIZE
    )

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# =============================================================================
# Prediction
# =============================================================================

def predict_image(image):

    processed_image = preprocess_image(
        image
    )

    probabilities = model.predict(
        processed_image,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(
            probabilities
        )
    )

    predicted_class = CLASS_NAMES[
        predicted_index
    ]

    confidence = float(
        probabilities[
            predicted_index
        ]
    )

    # -------------------------------------------------------------------------
    # Top 3 Predictions
    # -------------------------------------------------------------------------

    top_indices = np.argsort(
        probabilities
    )[-3:][::-1]

    top_predictions = []

    for index in top_indices:

        top_predictions.append({

            "class": CLASS_NAMES[
                index
            ],

            "confidence": float(
                probabilities[index]
            )

        })

    return (
        processed_image,
        probabilities,
        predicted_index,
        predicted_class,
        confidence,
        top_predictions
    )


# =============================================================================
# Grad-CAM
# =============================================================================

def make_gradcam_heatmap(
    processed_image,
    class_index
):

    """
    Generates Grad-CAM using the same architecture
    and procedure validated in the notebook.
    """

    # -------------------------------------------------------------------------
    # Apply augmentation
    # -------------------------------------------------------------------------

    augmentation = model.get_layer(
        "augmentation"
    )

    augmented_image = augmentation(
        processed_image,
        training=False
    )

    # -------------------------------------------------------------------------
    # Gradient calculation
    # -------------------------------------------------------------------------

    with tf.GradientTape() as tape:

        conv_outputs, backbone_output = (
            grad_model(
                augmented_image,
                training=False
            )
        )

        # Classification head
        x = model.get_layer(
            "global_average_pooling"
        )(
            backbone_output
        )

        x = model.get_layer(
            "dropout"
        )(
            x,
            training=False
        )

        predictions = model.get_layer(
            "predictions"
        )(
            x
        )

        class_score = predictions[
            0,
            class_index
        ]

    # -------------------------------------------------------------------------
    # Gradients
    # -------------------------------------------------------------------------

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    # Remove batch dimension
    conv_outputs = conv_outputs[0]

    gradients = gradients[0]

    # -------------------------------------------------------------------------
    # Global Average Pooling of gradients
    # -------------------------------------------------------------------------

    weights = tf.reduce_mean(
        gradients,
        axis=(0, 1)
    )

    # -------------------------------------------------------------------------
    # Weighted feature maps
    # -------------------------------------------------------------------------

    heatmap = tf.reduce_sum(
        conv_outputs * weights,
        axis=-1
    )

    # ReLU
    heatmap = tf.maximum(
        heatmap,
        0
    )

    # Normalize
    max_value = tf.reduce_max(
        heatmap
    )

    heatmap = tf.where(
        max_value > 0,
        heatmap / max_value,
        heatmap
    )

    return heatmap.numpy()


# =============================================================================
# Create Grad-CAM Overlay
# =============================================================================

def create_gradcam_overlay(
    original_image,
    heatmap
):

    # -------------------------------------------------------------------------
    # Convert original image to OpenCV format
    # -------------------------------------------------------------------------

    image_array = np.array(
        original_image.convert("RGB")
    )

    # Resize original image
    image_array = cv2.resize(
        image_array,
        IMAGE_SIZE
    )

    # Convert RGB → BGR
    image_bgr = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2BGR
    )

    # -------------------------------------------------------------------------
    # Resize heatmap
    # -------------------------------------------------------------------------

    heatmap_resized = cv2.resize(
        heatmap,
        IMAGE_SIZE
    )

    # Convert to 0–255
    heatmap_uint8 = np.uint8(
        255 * heatmap_resized
    )

    # -------------------------------------------------------------------------
    # Apply color map
    # -------------------------------------------------------------------------

    heatmap_color = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    # -------------------------------------------------------------------------
    # Overlay
    # -------------------------------------------------------------------------

    overlay = cv2.addWeighted(
        image_bgr,
        0.60,
        heatmap_color,
        0.40,
        0
    )

    # Convert BGR → RGB
    overlay_rgb = cv2.cvtColor(
        overlay,
        cv2.COLOR_BGR2RGB
    )

    return overlay_rgb


# =============================================================================
# Convert Image to Base64
# =============================================================================

def image_to_base64(image_array):

    image = Image.fromarray(
        image_array
    )

    buffer = BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=90
    )

    encoded_image = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return encoded_image


# =============================================================================
# Home Route
# =============================================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# =============================================================================
# Prediction API
# =============================================================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    try:

        # ---------------------------------------------------------------------
        # Check uploaded file
        # ---------------------------------------------------------------------

        if "image" not in request.files:

            return jsonify({
                "error":
                    "No image was uploaded."
            }), 400


        file = request.files[
            "image"
        ]


        if file.filename == "":

            return jsonify({
                "error":
                    "No image was selected."
            }), 400


        if not allowed_file(
            file.filename
        ):

            return jsonify({
                "error":
                    "Unsupported image format."
            }), 400


        # ---------------------------------------------------------------------
        # Open image
        # ---------------------------------------------------------------------

        image = Image.open(
            file.stream
        )


        # Keep original image for visualization
        original_image = image.copy()


        # ---------------------------------------------------------------------
        # Prediction
        # ---------------------------------------------------------------------

        (
            processed_image,
            probabilities,
            predicted_index,
            predicted_class,
            confidence,
            top_predictions
        ) = predict_image(
            image
        )


        # ---------------------------------------------------------------------
        # Grad-CAM
        # ---------------------------------------------------------------------

        heatmap = make_gradcam_heatmap(
            processed_image,
            predicted_index
        )


        # ---------------------------------------------------------------------
        # Create overlay
        # ---------------------------------------------------------------------

        gradcam_overlay = create_gradcam_overlay(
            original_image,
            heatmap
        )


        # ---------------------------------------------------------------------
        # Convert Grad-CAM to Base64
        # ---------------------------------------------------------------------

        gradcam_base64 = image_to_base64(
            gradcam_overlay
        )


        # ---------------------------------------------------------------------
        # Return response
        # ---------------------------------------------------------------------

        return jsonify({

            "predicted_class":
                predicted_class,

            "confidence":
                confidence,

            "top_predictions":
                top_predictions,

            "gradcam":
                gradcam_base64

        })


    except Exception as e:

        print(
            "Prediction error:",
            str(e)
        )

        return jsonify({

            "error":
                "An error occurred while processing the image."

        }), 500


# =============================================================================
# Run Application
# =============================================================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )