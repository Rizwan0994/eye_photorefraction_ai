# 🧿 Eye Refractive Error Screening using Photorefraction

This project implements a **camera-based refractive error screening system** using **photorefraction principles**.  
Eye images or video frames are sent from **hardware to a Flask server**, where computer vision is used to classify:

- **Myopia**
- **Hypermetropia**
- **Normal**

> ⚠️ Educational and screening purpose only. Not a medical diagnosis system.

---

## 🔬 Working Principle

The system analyzes the **retinal crescent reflection** formed on the pupil:

| Crescent Position | Result |
|------------------|--------|
| Opposite side | Myopia |
| Same side | Hypermetropia |
| No crescent | Normal |

Astigmatism detection is intentionally excluded.

---

## 🛠️ Tech Stack

- **Backend:** Flask (Python)
- **Vision:** OpenCV
- **Eye Detection:** MediaPipe FaceMesh
- **Hardware:** Camera / IR Camera
- **Execution:** CPU only

---

