# 🛒 Customer Purchase Prediction

> Predict whether an online shopper will make a purchase — using Machine Learning & Streamlit.

---

## 📌 Overview

Businesses lose revenue when they can't identify high-intent visitors.  
This project uses a **Random Forest Classifier** trained on the *Online Shoppers Intention* dataset to predict purchase intent based on browsing behaviour.

---

## 🖥️ App Preview

The Streamlit app has three tabs:
- **🔮 Predict** — Enter visitor details and get an instant prediction with confidence score
- **📊 Data Explorer** — View the dataset, distribution charts, and correlation heatmap
- **ℹ️ About** — Project info and how to run

---

## 🧠 Model

| Property       | Value                        |
|----------------|------------------------------|
| Algorithm      | Random Forest Classifier     |
| Trees          | 100                          |
| Test Size      | 20%                          |
| Target         | `Revenue` (Purchase: Yes/No) |

---

## 📊 Dataset

**Online Shoppers Intention Dataset** — available on [Kaggle](https://www.kaggle.com/datasets/imakash3011/online-shoppers-purchasing-intention-dataset)

Key features:
- Page views (Administrative, Informational, Product-Related)
- Bounce Rate, Exit Rate, Page Value
- Month, Visitor Type, Weekend flag

---

## 🚀 How to Run Locally

### 1. Clone the repo
```bash
git clone https://github.com/your-username/customer-purchase-prediction.git
cd customer-purchase-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
- Go to [Kaggle Dataset](https://www.kaggle.com/datasets/imakash3011/online-shoppers-purchasing-intention-dataset)
- Download `online_shoppers_intention.csv`
- Rename it to `online_shoppers.csv`
- Place it inside the `data/` folder

### 4. Train the model
```bash
python src/train.py
```
This saves `model/model.pkl`.

### 5. Launch the app
```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501` 🎉

---

## 📁 Project Structure

```
customer-purchase-prediction/
│
├── data/
│   └── online_shoppers.csv       ← Download from Kaggle
│
├── src/
│   ├── preprocess.py             ← Data cleaning & encoding
│   └── train.py                  ← Model training script
│
├── model/
│   └── model.pkl                 ← Saved trained model
│
├── app.py                        ← Streamlit web app
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔮 Future Improvements

- [ ] Try XGBoost / LightGBM for better accuracy
- [ ] Add SHAP explainability charts
- [ ] Deploy on Streamlit Cloud / Hugging Face Spaces
- [ ] Hyperparameter tuning with GridSearchCV

---

## 🛠️ Tech Stack

`Python` · `Pandas` · `Scikit-learn` · `Streamlit` · `Matplotlib` · `Seaborn`

---

## 📄 License

MIT License — free to use and modify.
