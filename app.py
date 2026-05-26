import os
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from predict import WastePredictor


ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
UPLOAD_FOLDER = os.path.join("static", "uploads")

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = os.path.join("model", "waste_classifier.h5")
LABELS_PATH = os.path.join("model", "class_names.txt")

# Lazy-loaded predictor (helps first-time users start app before training).
predictor = None


def allowed_file(filename: str) -> bool:
    """Validate allowed image extensions."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/api/upload", methods=["POST"])
def upload_image():
    """Upload image endpoint. Returns uploaded file URL."""
    if "file" not in request.files:
        return jsonify({"success": False, "message": "No file part in request."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"success": False, "message": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify(
            {
                "success": False,
                "message": "Invalid file type. Use png/jpg/jpeg/webp only.",
            }
        ), 400

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(file_path)
    file_url = f"/{file_path.replace(os.sep, '/')}"

    return jsonify(
        {
            "success": True,
            "message": "Image uploaded successfully.",
            "file_path": file_path,
            "file_url": file_url,
        }
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    """Prediction endpoint. Accepts an uploaded image file path."""
    global predictor
    data = request.get_json(silent=True) or {}
    image_path = data.get("file_path", "")

    if not image_path:
        return jsonify({"success": False, "message": "file_path is required."}), 400

    if not os.path.exists(image_path):
        return jsonify({"success": False, "message": "Image file not found."}), 404

    try:
        if predictor is None:
            predictor = WastePredictor(model_path=MODEL_PATH, labels_path=LABELS_PATH)
        result = predictor.predict(image_path)
        return jsonify({"success": True, "prediction": result}), 200
    except FileNotFoundError as error:
        return jsonify({"success": False, "message": str(error)}), 500
    except Exception as error:  # pylint: disable=broad-except
        return jsonify({"success": False, "message": f"Prediction failed: {error}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
