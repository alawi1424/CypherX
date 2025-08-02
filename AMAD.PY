import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils import compute_sample_weight
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score
)
from xgboost import XGBClassifier
import joblib

# 1. Load data
df = pd.read_csv("UNSW_NB15_training-set.csv", engine="python")

# 2. Select relevant features
selected_features = [
    'ct_dst_sport_ltm', 'sttl', 'swin', 'proto', 'ct_dst_src_ltm',
    'ct_state_ttl', 'dbytes', 'tcprtt', 'smean',
    'service', 'ct_srv_dst', 'label'
]
df = df[selected_features]

# 3. Handle missing values
df.fillna(0, inplace=True)

# 4. Encode categorical features and save encoders
encoders = {}
cat_cols = df.select_dtypes(include='object').columns.tolist()
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# Save encoders to file
joblib.dump(encoders, "label_encoders.joblib")

# 5. Split features and target
X = df.drop(columns=['label'])
y = df['label']

# 6. Compute class weights
sample_weights = compute_sample_weight(class_weight='balanced', y=y)

# 7. Train/test split
X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(
    X, y, sample_weights, test_size=0.2, random_state=42
)

# 8. Scale features and save scaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
joblib.dump(scaler, "scaler.joblib")

# 9. Train model and save
model = XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss',
    scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum()
)
model.fit(X_train, y_train, sample_weight=w_train)
model.save_model("xgb_unsw_nb15_top16.json")

# 10. Predict
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]  # Probability of attack (label = 1)

# 11. Evaluation
acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
print(f"Accuracy: {acc:.4f}\n\n{report}")

# 12. Confusion matrix with top-right and bottom-left cells in #f3f3f3
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5), facecolor='#f3f3f3')
sns.set(font_scale=1.2)

# Draw base heatmap without annotations
ax = sns.heatmap(cm, annot=False, fmt='d',
                 cmap=sns.light_palette("#800080", as_cmap=True),
                 xticklabels=['Normal', 'Attack'],
                 yticklabels=['Normal', 'Attack'],
                 linewidths=0.5, linecolor='white',
                 cbar=False)

# Annotate all cells manually and override specific ones
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        if (i, j) in [(0, 1), (1, 0)]:
            # Highlight top-right and bottom-left with #f3f3f3
            ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=True, color='#f3f3f3',
                                       edgecolor='white', linewidth=0.5))
            text_color = 'black'
        else:
            text_color = 'white'

        ax.text(j + 0.5, i + 0.5, cm[i, j],
                ha='center', va='center', color=text_color, fontsize=12)

plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix – Attack Detection')
plt.tight_layout()
plt.show()
