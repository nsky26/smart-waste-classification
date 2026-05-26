# Smart Waste Classification System

A simple AI + Flask web app that classifies waste images as:

- Organic Waste
- Recyclable Waste

The project includes a CNN model training script, a Flask backend API, and a responsive frontend for uploading images and viewing prediction confidence.

## Features

- Image upload with preview
- CNN-based waste classification
- Prediction confidence score
- Probability breakdown for each class
- Dark/light theme toggle
- Downloadable prediction report
- Training metrics saved as JSON and CSV

## Project Structure

```text
.
|-- app.py
|-- predict.py
|-- train_model.py
|-- requirements.txt
|-- dataset/
|   |-- train/
|   |   |-- O/
|   |   `-- R/
|   `-- val/
|       |-- O/
|       `-- R/
|-- model/
|   |-- waste_classifier.h5
|   |-- class_names.txt
|   |-- training_metrics.json
|   `-- training_metrics.csv
|-- static/
|   |-- css/
|   |-- js/
|   |-- uploads/
|   `-- charts/
`-- templates/
    `-- index.html
```

## Label Mapping

The trained model currently uses short internal labels:

```text
O -> Organic Waste
R -> Recyclable Waste
```

The app converts these labels into readable output names in `predict.py`.

## Setup

Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Model

Place images inside the dataset folders:

```text
dataset/train/O
dataset/train/R
dataset/val/O
dataset/val/R
```

Then run:

```bash
python train_model.py
```

This creates or updates:

- `model/waste_classifier.h5`
- `model/class_names.txt`
- `model/training_metrics.json`
- `model/training_metrics.csv`
- `static/charts/accuracy_loss.png`

## Run the App

```bash
python app.py
```

Open:

```text
http://localhost:5000
```

## Deploy to Railway

This app is ready for Railway with:

- `Procfile` for the production start command
- `runtime.txt` to use Python 3.11
- `/health` endpoint for optional Railway health checks

Install and log in to the Railway CLI:

```bash
npm install -g @railway/cli
railway login
```

Create/link a Railway project, then deploy from this folder:

```bash
railway init
railway up --no-gitignore
```

Use `--no-gitignore` because the trained model file is intentionally ignored by Git:

```text
model/waste_classifier.h5
```

The `.railwayignore` file keeps local-only folders like `venv311`, datasets, and uploads out of the deployment while still allowing the model file to be uploaded.

After deployment, open the Railway service settings and generate a public domain. Optionally set the healthcheck path to:

```text
/health
```

## API

### Upload Image

```http
POST /api/upload
```

Returns the saved image path.

### Predict Image

```http
POST /api/predict
```

Example request:

```json
{
  "file_path": "static/uploads/example.jpg"
}
```

Example response:

```json
{
  "success": true,
  "prediction": {
    "class_name": "Organic Waste",
    "confidence": 94.27,
    "probabilities": {
      "Organic Waste": 94.27,
      "Recyclable Waste": 5.73
    }
  }
}
```

## Contributing

Contributions are welcome. You can help by:

- Improving the model accuracy
- Adding more waste categories
- Improving the UI
- Adding tests
- Cleaning or expanding the dataset
- Improving documentation

To contribute:

1. Fork the repository.
2. Create a new branch.
3. Make your changes.
4. Open a pull request with a clear description.

## Future Ideas

- Use transfer learning with MobileNet or EfficientNet
- Add webcam/live prediction
- Add a confusion matrix and evaluation report
- Add deployment instructions
- Add more detailed dataset validation

## License

MIT License is recommended for this project.
