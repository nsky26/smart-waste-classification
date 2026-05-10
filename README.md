# Smart Waste Classification System using CNN

A beginner-to-intermediate AI + full-stack project that classifies waste images into:
- Plastic
- Paper
- Metal
- Glass
- Organic Waste (`organic_waste` folder name)

It includes model training, model serving APIs with Flask, and a modern responsive frontend with drag-and-drop upload, prediction confidence score, dark/light mode, loading animation, and report download.

---

## 1) Project Architecture

```
smart-waste-classification/
├── app.py                      # Flask server + upload/predict APIs
├── train_model.py              # CNN training pipeline
├── predict.py                  # Model loading + inference helper
├── requirements.txt            # Python dependencies
├── README.md                   # Complete project documentation
├── dataset/
│   ├── README.md               # Dataset format guidance
│   ├── train/
│   │   ├── plastic/
│   │   ├── paper/
│   │   ├── metal/
│   │   ├── glass/
│   │   └── organic_waste/
│   └── val/
│       ├── plastic/
│       ├── paper/
│       ├── metal/
│       ├── glass/
│       └── organic_waste/
├── model/
│   ├── waste_classifier.h5     # Generated after training
│   ├── class_names.txt         # Generated after training
│   ├── training_metrics.json   # Generated after training
│   └── training_metrics.csv    # Generated after training
├── static/
│   ├── css/
│   │   └── style.css           # Professional responsive styling
│   ├── js/
│   │   └── script.js           # Frontend logic + API calls
│   ├── uploads/                # Uploaded images at runtime
│   └── charts/
│       └── accuracy_loss.png   # Generated training graph
└── templates/
    └── index.html              # Main UI page
```

---

## 2) Why Each File Is Used

- `app.py`: Main backend entry point. Handles routes, validation, upload API, and prediction API.
- `train_model.py`: End-to-end training workflow:
  - dataset loading
  - preprocessing
  - image augmentation
  - CNN training
  - chart generation
  - metrics save
  - `.h5` model save
- `predict.py`: Reusable inference class (`WastePredictor`) to keep prediction logic modular.
- `templates/index.html`: Frontend layout for upload, preview, results, and controls.
- `static/css/style.css`: Clean modern UI, responsive layout, dark/light mode.
- `static/js/script.js`: Drag/drop upload, preview, loader state, API integration, report download.
- `requirements.txt`: Install all dependencies in one step.
- `dataset/README.md`: Keeps dataset format clear for beginners.
- `README.md`: GitHub-ready complete project documentation.

---

## 3) Installation and Setup

### Prerequisites
- Python 3.10+ recommended
- `pip`

### Step 1: Clone project
```bash
git clone <your-repo-url>
cd smart-waste-classification
```

### Step 2: Create virtual environment
```bash
python -m venv venv
```

Windows:
```bash
venv\Scripts\activate
```

Linux/Mac:
```bash
source venv/bin/activate
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

---

## 4) Dataset Setup

Put images in:
- `dataset/train/<class_name>/`
- `dataset/val/<class_name>/`

Classes used in this project:
- `plastic`
- `paper`
- `metal`
- `glass`
- `organic_waste`

Tip: Keep at least 100+ images per class for decent baseline performance.

---

## 5) Train the CNN Model

```bash
python train_model.py
```

After training, these files are generated automatically:
- `model/waste_classifier.h5`
- `model/class_names.txt`
- `model/training_metrics.json`
- `model/training_metrics.csv`
- `static/charts/accuracy_loss.png`

---

## 6) Run the Flask App

```bash
python app.py
```

Open in browser:
- [http://localhost:5000](http://localhost:5000)

---

## 7) API Endpoints

### `POST /api/upload`
- Uploads image file
- Returns saved file path + URL

### `POST /api/predict`
- Input JSON:
```json
{
  "file_path": "static/uploads/example.jpg"
}
```
- Returns:
```json
{
  "success": true,
  "prediction": {
    "class_name": "plastic",
    "confidence": 96.12,
    "probabilities": {
      "glass": 0.52,
      "metal": 1.14,
      "organic_waste": 0.38,
      "paper": 1.84,
      "plastic": 96.12
    }
  }
}
```

---

## 8) Features Implemented

- CNN-based 5-class waste image classifier
- Dataset loading + preprocessing
- Image augmentation for generalization
- Accuracy/loss graph generation (Matplotlib)
- Model saving as `.h5`
- Flask upload API + predict API
- Drag-and-drop upload UI
- Image preview before prediction
- Confidence score display
- Loading animation while predicting
- Error handling for invalid uploads/API errors
- Dark/light mode toggle with local storage
- Downloadable prediction report (`.json`)
- Responsive professional UI

---

## 9) Complete Execution Flow

1. User opens web app.
2. User drags/drops or selects image.
3. Frontend uploads image to `POST /api/upload`.
4. Backend validates and stores image in `static/uploads`.
5. User clicks **Predict Category**.
6. Frontend sends `file_path` to `POST /api/predict`.
7. Backend loads model (lazy load), preprocesses image, predicts class.
8. API returns class label + confidence + full class probabilities.
9. Frontend displays prediction and lets user download report.

---

## 10) Screenshots Section (Add Your Images)

Create a folder named `screenshots/` and add:
- `ui-light.png`
- `ui-dark.png`
- `prediction-result.png`
- `training-graph.png`

Then embed:
```md
## Screenshots
![Light UI](screenshots/ui-light.png)
![Dark UI](screenshots/ui-dark.png)
![Prediction Result](screenshots/prediction-result.png)
![Training Graph](screenshots/training-graph.png)
```

---

## 11) Error Handling Notes

- Backend rejects unsupported file types.
- Backend validates missing/invalid `file_path`.
- Frontend shows human-friendly error messages.
- Upload file size capped at 8 MB in Flask config.

---

## 12) Deployment Guide

### A) Render
1. Push project to GitHub.
2. Create new **Web Service** on Render.
3. Build command:
   - `pip install -r requirements.txt`
4. Start command:
   - `python app.py`
5. Add environment variable (optional):
   - `PYTHON_VERSION=3.10.13`
6. Deploy.

### B) Railway
1. Push code to GitHub.
2. Create new Railway project from repo.
3. Railway auto-detects Python app.
4. Set start command:
   - `python app.py`
5. Deploy and open generated public URL.

### C) AWS EC2 (Basic)
1. Launch Ubuntu EC2 instance.
2. SSH into server.
3. Install Python + pip.
4. Clone repo and install dependencies.
5. Run:
   - `python app.py`
6. Open port `5000` in security group.
7. (Recommended) Use `gunicorn` + `nginx` for production.

### D) GitHub
1. Initialize repository:
   - `git init`
2. Add files and commit.
3. Create GitHub repo and push.
4. Add screenshots, topics, and project description.

---

## 13) ATS-Friendly Resume Bullet Points

- Developed an end-to-end CNN-based waste image classification system (5 classes) using TensorFlow/Keras with data preprocessing, augmentation, and model evaluation pipelines.
- Built and deployed a Flask REST API for image upload and inference, returning class predictions with confidence scores and probability distribution.
- Engineered a responsive frontend using HTML/CSS/JavaScript featuring drag-and-drop upload, dark/light mode, live preview, loader states, and report export.
- Improved project maintainability by modularizing training, prediction, and serving layers, and documenting full setup/deployment workflows for GitHub and cloud platforms.

---

## 14) Interview Preparation

### 15 AI Interview Questions with Answers

1. **What is CNN and why used here?**  
   CNN is a neural network designed for images. It learns spatial patterns like edges, textures, and object shapes, making it ideal for waste image classification.

2. **Why normalize images (`/255.0`)?**  
   Normalization scales pixel values to `[0,1]`, stabilizing and speeding up training.

3. **What is image augmentation?**  
   It creates transformed copies of training images (rotation, shift, zoom, flip) to improve model generalization and reduce overfitting.

4. **Why use train and validation sets?**  
   Training set teaches the model. Validation set checks performance on unseen data during training.

5. **What does softmax output mean?**  
   It gives probability scores for each class, and the highest probability is selected as the predicted class.

6. **Why categorical crossentropy?**  
   It is the standard loss for multi-class classification with one-hot encoded labels.

7. **How do you detect overfitting?**  
   Validation loss increases while training loss keeps decreasing; validation accuracy stagnates or drops.

8. **How can overfitting be reduced?**  
   Data augmentation, dropout, more data, simpler model, early stopping, and regularization.

9. **What does dropout do?**  
   It randomly deactivates neurons during training to reduce co-adaptation and improve generalization.

10. **Why save model in `.h5`?**  
    `.h5` stores architecture + weights + training config in one file and is easy for beginners to load.

11. **How is inference different from training?**  
    Training updates weights using labeled data; inference uses fixed weights to predict new samples.

12. **Why return confidence score?**  
    It improves interpretability and helps users understand prediction certainty.

13. **How can this be improved for production?**  
    Use transfer learning (MobileNet/EfficientNet), better dataset balance, API auth, monitoring, and containerized deployment.

14. **Why modular files (`train_model.py`, `predict.py`, `app.py`)?**  
    Separation of concerns makes debugging, testing, and scaling easier.

15. **How would you evaluate final model quality?**  
    Use confusion matrix, precision, recall, F1-score, and class-wise error analysis in addition to accuracy.

### HR Round Project Explanation

"I built a Smart Waste Classification System to solve a practical sustainability problem. The system allows users to upload waste images and get instant category predictions like plastic, paper, metal, glass, or organic waste. I trained a CNN model using TensorFlow/Keras and integrated it into a Flask web application with a modern responsive UI. This project helped me strengthen end-to-end AI product skills, including model training, backend API development, frontend integration, and deployment planning."

### Developer Round Technical Explanation

"The project uses a custom CNN with three convolution blocks and dense layers for 5-class image classification. Data is loaded via `ImageDataGenerator` with augmentation in training and normalization in both training/inference. I export model artifacts (`.h5`, labels, metrics, and charts) and load them through a separate prediction module. Flask exposes two APIs: one for secure image upload and one for inference on stored image paths. The frontend is built in vanilla HTML/CSS/JS with drag-drop upload, API integration, theme toggle, and client-side report download. The architecture is modular so the model can later be replaced with transfer learning while preserving the API contract."

---

## 15) Future Improvements

- Replace custom CNN with transfer learning (MobileNetV2/EfficientNet) for higher accuracy.
- Add model versioning and experiment tracking (MLflow/W&B).
- Add JWT authentication and usage logging for API security/analytics.
- Containerize with Docker and deploy using CI/CD.
- Add multilingual UI and accessibility enhancements.
- Add webcam/live-stream classification.

---

## 16) GitHub Project Description

**AI-powered Smart Waste Classification System built with TensorFlow CNN, Flask APIs, and a modern responsive frontend. Supports drag-drop upload, confidence scoring, dark/light mode, and downloadable prediction reports for real-world sustainability use cases.**

---

## 17) LinkedIn Showcase Post

🚀 Excited to share my latest AI + Full-Stack project: **Smart Waste Classification System using CNN**!

I built an end-to-end solution that classifies waste images into **Plastic, Paper, Metal, Glass, and Organic Waste**.

### What I implemented:
- TensorFlow/Keras CNN model training pipeline
- Data preprocessing + augmentation
- Flask backend APIs for upload and prediction
- Modern responsive frontend with drag-drop upload
- Confidence scores, loading states, dark/light mode
- Downloadable prediction report JSON

### Tech Stack:
`Python`, `Flask`, `TensorFlow`, `Keras`, `NumPy`, `Pandas`, `Matplotlib`, `HTML`, `CSS`, `JavaScript`

This project helped me bridge ML modeling with production-style application development.

#AI #MachineLearning #DeepLearning #ComputerVision #Flask #TensorFlow #WebDevelopment #Python #PortfolioProject

---

## 18) License

Use MIT License (recommended for open-source portfolio projects).
