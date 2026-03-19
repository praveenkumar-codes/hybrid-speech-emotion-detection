# 🎧 Speech Emotion Recognition AI

## Overview

This project uses Deep Learning to detect human emotions from speech audio.
It uses a hybrid model with CNN, LSTM, and Attention mechanism, along with a Flask-based web app to upload audio and predict emotion.

---

##  Project Structure

```
speech-emotion-recognition/
│
├── models/
│   └── model.py        # Deep learning model
│
├── utils/
│   └── feature.py      # Feature extraction
│
├── templates/
│   └── index.html      # Frontend UI
│
├── app.py              # Flask backend
├── test.py             # Test with audio file
├── realtime.py         # Real-time mic prediction
├── model.pth           # Trained model
├── requirements.txt    # Dependencies
└── README.md
```

---

## Technologies Used

* Python
* PyTorch
* Librosa
* Flask
* HTML, CSS

---

## ▶️ How to Run the Project

### 1️⃣ Clone Repository

```
git clone https://github.com/your-username/speech-emotion-recognition.git
cd speech-emotion-recognition
```

---

### 2️⃣ Install Dependencies

```
pip install -r requirements.txt
```

---

### 3️⃣ Run Application

```
python app.py
```

---

### 4️⃣ Open Browser

```
http://127.0.0.1:5000/
```

---

## Features

* Upload `.wav` audio file
* Detect emotion using AI model
* Real-time microphone support
* Attention-based deep learning model
* Simple and clean UI

---

## Emotions Detected

* Neutral
* Happy
* Sad
* Angry

---

## Future Improvements

* Improve model accuracy
* Add confidence score display
* Browser-based live recording
* Deploy online (Render / Railway)
* Mobile app integration

---

## 👨‍💻 Author

**Praveen Thumma**

---

## ⭐ If you like this project

Give it a ⭐ on GitHub!
