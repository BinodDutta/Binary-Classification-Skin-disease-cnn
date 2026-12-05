# Hybrid Quantum-Classical Skin Lesion Classification API

A FastAPI-based machine learning service for binary skin lesion classification using a hybrid **EfficientNet-B0 + Quantum Machine Learning (QML)** architecture trained on a balanced version of the **HAM10000** dataset. The model combines dermatoscopic image features with patient metadata to provide diagnostic predictions via a containerized REST API.

---

## 📁 Repository Structure

```text
├── HAM10000_Binary_Balanced/   # Balanced binary dataset derived from HAM10000
├── Dockerfile                  # Docker configuration for containerized deployment
├── .dockerignore               # Files excluded from Docker build context
├── .gitignore                  # Files excluded from Git version control
├── description.json            # Model/class descriptions and API metadata
├── effnet_b0_qml_v0.pth        # Pre-trained PyTorch weights (EfficientNet-B0 + QML)
├── main.py                     # FastAPI application and inference endpoints
├── metadata_columns.pkl        # Serialized feature column names for patient metadata
├── metadata_scaler.pkl         # Serialized scikit-learn scaler for metadata preprocessing
├── model.py                    # Hybrid PyTorch + QML model architecture definition
└── requirements.txt            # Python dependencies
```

---

## 🧠 Model Architecture

* **Visual Backbone:** `EfficientNet-B0` for extracting spatial features from dermatoscopic skin lesion images.
* **Tabular/Metadata Pipeline:** Preprocesses patient clinical metadata (e.g., age, sex, localization) using `metadata_columns.pkl` and `metadata_scaler.pkl`.
* **Quantum Layer (QML):** Integrates a variational quantum circuit layer alongside classical neural network layers (`effnet_b0_qml_v0.pth`) for binary classification (e.g., Benign vs. Malignant).

---

## 🚀 Getting Started

### 1. Local Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd <repository-name>
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the FastAPI server:**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```

### 2. Docker Deployment

1. **Build the Docker image:**
   ```bash
   docker build -t ham10000-qml-api .
   ```

2. **Run the container:**
   ```bash
   docker run -d -p 8000:8000 --name qml-classifier ham10000-qml-api
   ```

---

## 📡 API Usage

Once the server is running, interactive API documentation (Swagger UI) is available at:
* **Swagger UI:** `http://localhost:8000/docs`
* **ReDoc:** `http://localhost:8000/redoc`

### Example Inference Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample_lesion.jpg" \
  -F "age=45" \
  -F "sex=male" \
  -F "localization=back"
```
*(Note: Adjust endpoint path and form fields to match your exact implementation in `main.py`.)*

---

## ⚠️ Disclaimer

This project is intended for **research and educational purposes only**. It is not a certified medical device and should not be used as a substitute for professional medical diagnosis.
````[cite: 1]
