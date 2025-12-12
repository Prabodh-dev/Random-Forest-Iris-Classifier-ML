# Random Forest Iris Classifier

A clean beginner-friendly Machine Learning project using **Random Forest Classification**
to classify Iris flowers into:

- setosa
- versicolor
- virginica

This repo demonstrates a simple end-to-end ML workflow:

- Train/Test split
- Model training (RandomForestClassifier)
- Evaluation (accuracy, confusion matrix, classification report)
- Feature importance
- Saving/loading the model
- CLI-based prediction script

---

## 📂 Project Structure

```text
random-forest-iris-classifier/
├─ models/                # saved model (created after training)
├─ src/
│  ├─ train.py            # trains + evaluates + saves model
│  └─ predict.py          # CLI predictor
├─ .gitignore
└─ requirements.txt
```
