import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils import compute_sample_weight
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 1. Load data
df = pd.read_csv("UNSW_NB15_training-set.csv", engine="python")

# 2. Select features
selected_features = [
    'ct_dst_sport_ltm', 'sttl', 'swin', 'proto', 'ct_dst_src_ltm',
    'ct_state_ttl', 'dbytes', 'tcprtt', 'smean',
    'service', 'ct_srv_dst', 'label', 'attack_cat'
]
df = df[selected_features]

# 3. Fill missing values
df.fillna(0, inplace=True)

# 4. Encode categorical features (proto, service)
cat_cols = ['proto', 'service']
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# Save encoders
joblib.dump(encoders, "label_encoders.joblib")

# ========== Binary Classification ==========
X_bin = df.drop(columns=['label', 'attack_cat'])
y_bin = df['label']
weights_bin = compute_sample_weight(class_weight='balanced', y=y_bin)

X_train_bin, X_test_bin, y_train_bin, y_test_bin, w_train_bin, w_test_bin = train_test_split(
    X_bin, y_bin, weights_bin, test_size=0.2, random_state=42
)

scaler_bin = StandardScaler()
X_train_bin = scaler_bin.fit_transform(X_train_bin)
X_test_bin = scaler_bin.transform(X_test_bin)
joblib.dump(scaler_bin, "scaler_binary.joblib")

model_bin = XGBClassifier(
    eval_metric='logloss',
    scale_pos_weight=(y_train_bin == 0).sum() / (y_train_bin == 1).sum()
)
model_bin.fit(X_train_bin, y_train_bin, sample_weight=w_train_bin)
model_bin.save_model("xgb_binary_label.json")

y_pred_bin = model_bin.predict(X_test_bin)
acc_bin = accuracy_score(y_test_bin, y_pred_bin)
print(f"[Binary] Accuracy: {acc_bin:.4f}")
print(classification_report(y_test_bin, y_pred_bin))

# ========== Multi-Class Classification ==========
df_attack = df[df['label'] == 1].copy()  # filter attack rows only

# Remove 'Analysis' and 'Backdoor' from attack_cat
df_attack = df_attack[~df_attack['attack_cat'].isin(['Analysis', 'Backdoor'])]

# Encode attack_cat
attack_encoder = LabelEncoder()
df_attack['attack_cat'] = attack_encoder.fit_transform(df_attack['attack_cat'].astype(str))
joblib.dump(attack_encoder, "attack_cat_encoder.joblib")

X_multi = df_attack.drop(columns=['label', 'attack_cat'])
y_multi = df_attack['attack_cat']
weights_multi = compute_sample_weight(class_weight='balanced', y=y_multi)

X_train_multi, X_test_multi, y_train_multi, y_test_multi, w_train_multi, w_test_multi = train_test_split(
    X_multi, y_multi, weights_multi, test_size=0.2, random_state=42
)

scaler_multi = StandardScaler()
X_train_multi = scaler_multi.fit_transform(X_train_multi)
X_test_multi = scaler_multi.transform(X_test_multi)
joblib.dump(scaler_multi, "scaler_multiclass.joblib")

model_multi = XGBClassifier(eval_metric='mlogloss')
model_multi.fit(X_train_multi, y_train_multi, sample_weight=w_train_multi)
model_multi.save_model("xgb_attack_cat.json")

y_pred_multi = model_multi.predict(X_test_multi)
acc_multi = accuracy_score(y_test_multi, y_pred_multi)
print(f"\n[Multi-Class] Accuracy: {acc_multi:.4f}")
print(classification_report(y_test_multi, y_pred_multi, target_names=attack_encoder.classes_))
