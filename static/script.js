// ============================================================
// Elements
// ============================================================

const imageInput =
    document.getElementById("imageInput");

const dropZone =
    document.getElementById("dropZone");

const imagePreview =
    document.getElementById("imagePreview");

const previewContainer =
    document.getElementById("previewContainer");

const predictButton =
    document.getElementById("predictButton");

const removeButton =
    document.getElementById("removeButton");

const loading =
    document.getElementById("loading");

const errorMessage =
    document.getElementById("errorMessage");

const results =
    document.getElementById("results");

const predictedClass =
    document.getElementById("predictedClass");

const confidenceValue =
    document.getElementById("confidenceValue");

const confidenceProgress =
    document.getElementById("confidenceProgress");

const topPredictions =
    document.getElementById("topPredictions");

const gradcamImage =
    document.getElementById("gradcamImage");


// ============================================================
// Selected File
// ============================================================

let selectedFile = null;


// ============================================================
// File Selection
// ============================================================

imageInput.addEventListener(
    "change",
    function () {

        if (
            this.files &&
            this.files.length > 0
        ) {

            handleFile(
                this.files[0]
            );
        }

    }
);


// ============================================================
// Handle File
// ============================================================

function handleFile(file) {

    if (!file.type.startsWith("image/")) {

        showError(
            "Please select a valid image file."
        );

        return;
    }


    selectedFile = file;


    // Preview
    const reader =
        new FileReader();


    reader.onload = function (event) {

        imagePreview.src =
            event.target.result;

        previewContainer.classList.remove(
            "hidden"
        );

        predictButton.disabled =
            false;

    };


    reader.readAsDataURL(file);


    hideError();

    results.classList.add(
        "hidden"
    );
}


// ============================================================
// Drag & Drop
// ============================================================

dropZone.addEventListener(
    "dragover",
    function (event) {

        event.preventDefault();

        dropZone.classList.add(
            "dragover"
        );

    }
);


dropZone.addEventListener(
    "dragleave",
    function () {

        dropZone.classList.remove(
            "dragover"
        );

    }
);


dropZone.addEventListener(
    "drop",
    function (event) {

        event.preventDefault();

        dropZone.classList.remove(
            "dragover"
        );


        const files =
            event.dataTransfer.files;


        if (
            files &&
            files.length > 0
        ) {

            handleFile(
                files[0]
            );
        }

    }
);


// ============================================================
// Remove Image
// ============================================================

removeButton.addEventListener(
    "click",
    function () {

        selectedFile = null;

        imageInput.value = "";

        imagePreview.src = "";

        previewContainer.classList.add(
            "hidden"
        );

        predictButton.disabled =
            true;

        results.classList.add(
            "hidden"
        );

        hideError();

    }
);


// ============================================================
// Predict
// ============================================================

predictButton.addEventListener(
    "click",
    async function () {

        if (!selectedFile) {

            showError(
                "Please select an image first."
            );

            return;
        }


        // Show loading
        loading.classList.remove(
            "hidden"
        );

        predictButton.disabled =
            true;

        results.classList.add(
            "hidden"
        );

        hideError();


        // Create form data
        const formData =
            new FormData();


        formData.append(
            "image",
            selectedFile
        );


        try {

            const response =
                await fetch(
                    "/predict",
                    {
                        method: "POST",
                        body: formData
                    }
                );


            const data =
                await response.json();


            if (!response.ok) {

                throw new Error(
                    data.error ||
                    "Prediction failed."
                );
            }


            displayResults(
                data
            );

        }
        catch (error) {

            console.error(
                error
            );

            showError(
                error.message
            );

        }
        finally {

            loading.classList.add(
                "hidden"
            );

            predictButton.disabled =
                false;
        }

    }
);


// ============================================================
// Display Results
// ============================================================

function displayResults(data) {

    // Main prediction
    predictedClass.textContent =
        formatClassName(
            data.predicted_class
        );


    // Confidence
    const confidence =
        data.confidence * 100;


    confidenceValue.textContent =
        confidence.toFixed(2) + "%";


    confidenceProgress.style.width =
        confidence + "%";


    // Top 3
    topPredictions.innerHTML =
        "";


    data.top_predictions.forEach(
        function (prediction, index) {

            const confidence =
                prediction.confidence * 100;


            const item =
                document.createElement(
                    "div"
                );


            item.className =
                "prediction-item";


            item.innerHTML = `

                <div class="prediction-rank">
                    ${index + 1}
                </div>

                <div class="prediction-info">

                    <div class="prediction-name">
                        ${formatClassName(
                            prediction.class
                        )}
                    </div>

                    <div class="prediction-confidence">
                        ${confidence.toFixed(2)}%
                    </div>

                </div>

            `;


            topPredictions.appendChild(
                item
            );

        }
    );

    // ============================================================
    // Grad-CAM
    // ============================================================

    if (data.gradcam) {

        gradcamImage.src =
            "data:image/jpeg;base64," +
            data.gradcam;
    }

    results.classList.remove(
        "hidden"
    );


    // Scroll to results
    results.scrollIntoView({
        behavior: "smooth",
        block: "start"
    });
}


// ============================================================
// Format Class Name
// ============================================================

function formatClassName(name) {

    return name
        .replaceAll(
            "___",
            " - "
        )
        .replaceAll(
            "_",
            " "
        );
}


// ============================================================
// Error Handling
// ============================================================

function showError(message) {

    errorMessage.textContent =
        message;

    errorMessage.classList.remove(
        "hidden"
    );
}


function hideError() {

    errorMessage.classList.add(
        "hidden"
    );

    errorMessage.textContent =
        "";
}