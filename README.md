# Dynamic Hand Gesture Recognition using SNN

This is my BTech final year project.

The system recognizes dynamic hand gestures and converts them into text using a Spiking Neural Network (SNN) with a real-time web interface.

---

## 🔹 Project Workflow

1. **Data Collection**
   - Gestures are recorded using `record_dynamic.py`
   - A custom dataset is created using webcam input

2. **Preprocessing**
   - Raw gesture data is converted into spike-based representation
   - Implemented using `preprocess_dynamic.py`

3. **Model Training**
   - Spiking Neural Network is trained using `train.py`

4. **Testing (CLI)**
   - Real-time gesture recognition using webcam via `realtime.py`

5. **Web Deployment**
   - Backend API using Flask (`server.py`)
   - Frontend interface (`index.html`)

---

## 🔹 Features

- Real-time gesture recognition
- Custom dataset creation
- Spiking Neural Network (SNN) model
- Live webcam integration
- Web-based interface
- Speech output for recognized gestures

---

## 🔹 How to Run

### 1. Install Dependencies
pip install -r requirements.txt

---

### 2. Create Dataset (Required)
python record_dynamic.py

Note: This step is mandatory since the dataset is not included.

---

### 3. Preprocess Data
python preprocess_dynamic.py

---

### 4. Train Model
python train.py

---

### 5. Test Model (CLI)
python realtime.py

---

### 6. Run Web Application
python server.py

Then open `index.html` in your browser.

---

## 🔹 Project Structure

- `record_dynamic.py` → Dataset creation  
- `preprocess_dynamic.py` → Data preprocessing  
- `train.py` → Model training  
- `realtime.py` → CLI-based testing  
- `server.py` → Backend API  
- `index.html` → Frontend interface  

---

## 🔹 Important Notes

- Dataset is not included due to large size
- Trained model files (.pth) are not included
- Users must generate dataset and train the model before running predictions

---

## 🔹 Tech Stack

- Python
- PyTorch
- OpenCV
- MediaPipe
- Flask
- HTML, CSS, JavaScript

---

## 🔹 Author

BTech Final Year Project
