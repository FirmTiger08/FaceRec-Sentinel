# FaceRec: Sentinel Biometric HUD 🦾

FaceRec is a high-performance, real-time facial recognition platform built with a futuristic Cyberpunk HUD aesthetic. It bridges state-of-the-art Deep Learning with a robust Web-based management architecture.

## 🚀 Features

*   **Deep Learning Pipeline**: Utilizes the **Facenet512** architecture for high-accuracy biometric feature extraction.
*   **Vector Search Engine**: Powered by **ChromaDB** for sub-millisecond similarity searches across high-dimensional embeddings.
*   **Hybrid Management Hub**: A **Django-based** dashboard for managing subject metadata (Age, Fun Facts) with a built-in REST API.
*   **Sentinel Real-time HUD**: A custom **OpenCV** interface featuring multi-subject centroid tracking and futuristic UI overlays.
*   **Privacy First**: All processing and data storage (ChromaDB + SQLite) occur locally for maximum security.

## 🏗️ Architecture

```mermaid
graph TD
    A[Webcam Feed] --> B[OpenCV Processing]
    B --> C[DeepFace / Facenet512]
    C --> D[512-D Embeddings]
    D --> E{ChromaDB Vector Store}
    E -->|ID Match| F[FaceRec REST API]
    F -->|Metadata| G[Cyberpunk HUD Overlay]
    H[Django Admin Hub] -->|Manage Subjects| F
```

## 🛠️ Tech Stack

*   **AI/CV**: DeepFace, OpenCV, TensorFlow
*   **Database**: ChromaDB (Vector Store), SQLite (Metadata)
*   **Backend**: Django, Django Rest Framework
*   **Frontend**: HTML5/CSS3 (Cyberpunk HUD Aesthetic)

## 🚦 Getting Started

### 1. Installation
Clone the repository and install the dependencies:
```bash
git clone https://github.com/FirmTiger08/FaceRec-Sentinel.git
cd FaceRec
pip install -r requirements.txt
```

### 2. Database Setup
Initialize the Django management database:
```bash
python manage.py makemigrations
python manage.py migrate
```

### 3. Running the Platform
First, start the Django Command Center:
```bash
python manage.py runserver 9999
```

Then, launch the Real-time Recognition HUD from the web dashboard or manually:
```bash
python recognize.py
```

## 📜 License
This project is licensed under the MIT License - see the LICENSE file for details.
