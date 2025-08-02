
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils import compute_sample_weight

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report

import joblib

# 1. Load data
df = pd.read_csv("UNSW_NB15_training-set.csv", engine="python")

# 2. Keep only the top 16 features + label
selected_features = [
    'dur', 'proto', 'service', 'state', 'spkts', 'dpkts', 'sbytes', 'dbytes',
    'rate', 'sttl', 'dttl', 'sload', 'dload', 'sloss', 'dloss', 'sinpkt',
    'dinpkt', 'sjit', 'djit', 'swin', 'stcpb', 'dtcpb', 'dwin', 'tcprtt',
    'synack', 'ackdat', 'smean', 'dmean', 'trans_depth', 'response_body_len',
    'ct_srv_src', 'ct_state_ttl', 'ct_dst_ltm', 'ct_src_dport_ltm',
    'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'is_ftp_login', 'ct_ftp_cmd',
    'ct_flw_http_mthd', 'ct_src_ltm', 'ct_srv_dst', 'is_sm_ips_ports','label'
]

df = df[selected_features]

# 3. Handle missing values
df.fillna(0, inplace=True)

# 4. Encode categorical features
cat_cols = df.select_dtypes(include='object').columns.tolist()
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))

# 5. Separate features and target
X = df.drop(columns=['label'])
y = df['label']

# 6. Compute class weights
sample_weights = compute_sample_weight(class_weight='balanced', y=y)

# 7. Train/test split
X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(
    X, y, sample_weights, test_size=0.2, random_state=42
)

# 8. Scale numerical features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
joblib.dump(scaler, "scaler.joblib")
# 9. Train XGBoost model
model = XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss',
    scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum()
)
model.fit(X_train, y_train, sample_weight=w_train)

# 10. Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
print(f"Accuracy: {acc:.4f}\n\n{report}")

import numpy as np
feat_imp = model.feature_importances_
feat_names = X.columns if hasattr(X, 'columns') else None
if feat_names is not None:
    imp_df = pd.DataFrame({
        'feature': feat_names,
        'importance': feat_imp
    }).sort_values(by='importance', ascending=False).head(20)
    print("Top 20 Feature Importances:")
    print(imp_df.to_string(index=False))

# 11. Save model & report
model.save_model("xgb_unsw_nb15_top16.json")
with open("unsw_nb15_top16_report.txt", "w") as f:
    f.write(f"Accuracy: {acc:.4f}\n\n{report}")
