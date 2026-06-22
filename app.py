import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# مكاتب الذكاء الاصطناعي والخوارزميات المطلوبة والبونص
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler

# الخوارزميات الـ 5 المطلوبة + البونص (XGBoost)
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

# إعدادات الصفحة الخاصة بالموقع
st.set_page_config(page_title="Intelligent Diabetes Prediction System", layout="wide", initial_sidebar_state="expanded")

# تصميم الواجهة بالإنجليزية وتثبيت السطوع لمنع البهتان
st.markdown("""
    <style>
    .main { text-align: left; direction: ltr; }
    div.stButton > button:first-child { background-color: #009688; color:white; font-size:18px; width: 100%; }
    h1, h2, h3 { color: #1E3A8A; text-align: center; }
    
    /* منع البهتان والتجميد المؤقت عند تغيير القيم */
    div[data-testid="stAppViewBlockContainer"], div.stApp, [data-testid="stRenderBlockContainer"] {
        opacity: 1 !important;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🏥 Intelligent Diabetes Early Prediction & Clinical Decision Support System")
st.write("---")

# 1. تضمين وقراءة البيانات تلقائياً من مجلد المشروع مباشرة
st.sidebar.header("📁 Data Hub & Control Panel")

# تحديد اسم ملف البيانات المضمن ثابتًا في المجلد
DATASET_PATH = "diabetes.csv"

if os.path.exists(DATASET_PATH):
    # قراءة البيانات مباشرة دون تدخل المستخدم
    df = pd.read_csv(DATASET_PATH)
    st.sidebar.success("📊 Dataset `diabetes.csv` loaded automatically from system core!")
    
    st.subheader("📊 Real-Time Embedded Dataset Overview")
    st.dataframe(df.head(), use_container_width=True)
    
    # تقسيم البيانات إلى مدخلات ومخرجات
    X = df.drop(columns=['Outcome'])
    y = df['Outcome']
    
    # تحجيم وتجهيز البيانات (Scaling) لضمان دقة أعلى في SVM و KNN
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # تقسيم البيانات لتدريب واختبار
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # تعريف النماذج الـ 5 المطلوبة + البونص
    models = {
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "SVM": SVC(probability=True, random_state=42),
        "KNN": KNeighborsClassifier(),
        "XGBoost (Bonus)": XGBClassifier(random_state=42, eval_metric='logloss')
    }
    
    # 2. تطبيق الـ Hyperparameter tuning و Cross-validation (Bonus)
    with st.spinner('🔄 Training models globally and running 5-Fold Cross-Validation...'):
        
        # ضبط معلمات شجرة القرار
        dt_param = {'max_depth': [3, 5, 7, None], 'min_samples_split': [2, 5, 10]}
        grid_dt = GridSearchCV(models["Decision Tree"], dt_param, cv=5)
        grid_dt.fit(X_train, y_train)
        models["Decision Tree"] = grid_dt.best_estimator_
        
        # ضبط معلمات الغابة العشوائية
        rf_param = {'n_estimators': [50, 100, 150], 'max_depth': [5, 10, None]}
        grid_rf = GridSearchCV(models["Random Forest"], rf_param, cv=5)
        grid_rf.fit(X_train, y_train)
        models["Random Forest"] = grid_rf.best_estimator_

    # حساب المقاييس لكل النماذج
    results = {}
    confusion_matrices = {}
    roc_curves = {}
    
    for name, model in models.items():
        # التدريب
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        
        # حساب التحقق المتبادل (Cross Validation - 5 Folds) (Bonus)
        cv_scores = cross_val_score(model, X_scaled, y, cv=5)
        
        # تخزين المقاييس
        results[name] = {
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds),
            "Recall": recall_score(y_test, preds),
            "F1-Score": f1_score(y_test, preds),
            "CV_Mean_Accuracy": cv_scores.mean()
        }
        
        confusion_matrices[name] = confusion_matrix(y_test, preds)
        
        # حساب الـ ROC Curve (Bonus)
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_curves[name] = (fpr, tpr, auc(fpr, tpr))
        
    # تحويل النتائج إلى DataFrame لعرضها ومقارنتها
    df_results = pd.DataFrame(results).T
    
    st.subheader("🏆 Algorithm Performance Comparison Metrics Dashboard")
    st.dataframe(df_results.style.highlight_max(axis=0, color='#B2DFDB'), use_container_width=True)
    
    # العثور على النموذج الأفضل وحفظه تلقائياً (Model Saving - Bonus)
    best_model_name = df_results['Accuracy'].idxmax()
    best_model = models[best_model_name]
    joblib.dump(best_model, "best_diabetes_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    
    st.success(f"💾 **Success:** The optimal model **{best_model_name}** has been automatically serialized and saved to `best_diabetes_model.pkl` (Model Saving Feature - Bonus)")
    
    # 3. عرض الرسوم البيانية: مصفوفة الارتياب ومنحنى ROC وأهمية الميزات (Bonus)
    st.write("---")
    st.subheader("📈 Advanced Predictive Analytics & Visualizations")
    
    tab1, tab2, tab3 = st.tabs(["🧩 Confusion Matrix Grid", "📉 ROC Curve Analysis", "🔑 Feature Importance Weight"])
    
    with tab1:
        st.write("### Evaluation Grid: Actual vs. Predicted Outcomes")
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        for i, (name, matrix) in enumerate(confusion_matrices.items()):
            sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues', ax=axes[i], cbar=False)
            axes[i].set_title(f"Confusion Matrix: {name}")
            axes[i].set_xlabel("Predicted Label")
            axes[i].set_ylabel("Actual Label")
        plt.tight_layout()
        st.pyplot(fig)
        
    with tab2:
        st.write("### ROC Curves & Area Under Curve (AUC) Biomedical Evaluation")
        fig_roc, ax_roc = plt.subplots(figsize=(10, 6))
        for name, (fpr, tpr, roc_auc) in roc_curves.items():
            ax_roc.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')
        ax_roc.plot([0, 1], [0, 1], 'k--')
        ax_roc.set_xlabel('False Positive Rate (1 - Specificity)')
        ax_roc.set_ylabel('True Positive Rate (Sensitivity)')
        ax_roc.set_title('ROC Curves Comparison')
        ax_roc.legend(loc='lower right')
        st.pyplot(fig_roc)
        
    with tab3:
        st.write("### Clinical Feature Importance Distribution (Extracted via Random Forest)")
        if "Random Forest" in models:
            importances = models["Random Forest"].feature_importances_
            indices = np.argsort(importances)[::-1]
            features = X.columns
            
            fig_feat, ax_feat = plt.subplots(figsize=(10, 5))
            sns.barplot(x=importances[indices], y=features[indices], palette="viridis", ax=ax_feat)
            ax_feat.set_title("Feature Importance Analysis")
            ax_feat.set_xlabel("Relative Importance Score")
            st.pyplot(fig_feat)

    # 4. التنبؤ الفوري والمباشر لحالة مريض جديد (Deployment Interaction)
    st.write("---")
    st.subheader("🔮 Smart Prediction Clinic: Real-Time Patient Check")
    st.write("Input the patient's clinical measurements below to evaluate their diagnosis status automatically:")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
        insulin = st.number_input("Insulin (μU/ml)", min_value=0, max_value=900, value=79)
    with col2:
        glucose = st.number_input("Glucose (mg/dL)", min_value=0, max_value=200, value=120)
        bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=32.0)
    with col3:
        bp = st.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=150, value=70)
        pedigree = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.47)
    with col4:
        skin = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20)
        age = st.number_input("Age (Years)", min_value=21, max_value=100, value=33)

    if st.button("🚀 Run AI Diagnostic Prediction"):
        # تجهيز بيانات المريض المدخلة بنفس الطريقة وتطبيق الـ Scaling
        input_data = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, pedigree, age]])
        input_scaled = scaler.transform(input_data)
        
        # استخدام النموذج المحفوظ للتنبؤ
        prediction = best_model.predict(input_scaled)
        prediction_proba = best_model.predict_proba(input_scaled)[0][1]
        
        st.write("---")
        if prediction[0] == 1:
            st.error(f"🚨 **Diagnostic Result:** High risk of Diabetes detected. (Model Confidence: {prediction_proba*100:.1f}%)")
        else:
            st.success(f"💚 **Diagnostic Result:** Patient is healthy and clear. (Model Confidence: {(1-prediction_proba)*100:.1f}%)")

else:
    # رسالة أمان في حال لم يجد ملف الداتاسيت في نفس المجلد
    st.error(f"⚠️ Error: `{DATASET_PATH}` not found in the project root directory. Please make sure the file is placed next to `app.py`.")