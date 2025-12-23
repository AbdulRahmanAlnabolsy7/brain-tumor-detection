const imageInput = document.getElementById("imageInput");
const predictBtn = document.getElementById("predictBtn");
const resultText = document.getElementById("resultText");
const previewImg = document.getElementById("previewImg");

imageInput.addEventListener("change", () => {
    const file = imageInput.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = () => {
        previewImg.src = reader.result;
        previewImg.style.height = "300px";
        previewImg.style.width = "300px";
    };
    reader.readAsDataURL(file);
});

predictBtn.addEventListener("click", () => {
    const file = imageInput.files[0];
    if (!file) {
        resultText.textContent = "Please upload an image first!";
        resultText.style.color = "#ff6b6b";
        return;
    }

    predictBtn.disabled = true;
    predictBtn.textContent = "Predicting...";
    resultText.textContent = "";

    const formData = new FormData();
    formData.append("image", file);

    fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        predictBtn.disabled = false;
        predictBtn.textContent = "Predict";

        if (data.prediction === "Tumor") {
            resultText.textContent = `Tumor | Confidence: ${data.confidence}`;
            resultText.style.color = "#ff5252";
        } else {
            resultText.textContent = `No Tumor | Confidence: ${data.confidence}`;
            resultText.style.color = "#69f0ae";
        }
    })
    .catch(err => {
        predictBtn.disabled = false;
        predictBtn.textContent = "Predict";
        resultText.textContent = "Error during prediction!";
        resultText.style.color = "#ff6b6b";
        console.error(err);
    });
});
