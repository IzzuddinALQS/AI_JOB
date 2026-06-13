import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# ============================================================
# 1. LOAD DATA
# ============================================================
df = pd.read_csv('global_ai_jobs.csv')
print("Data loaded:", df.shape)

# ============================================================
# 2. PREPROCESSING
# ============================================================
# Pilih fitur yang relevan berdasarkan EDA
features = ['experience_level', 'experience_years', 'job_role', 'country']
target   = 'salary_usd'

df_model = df[features + [target]].copy()

# Label Encoding untuk experience_level (ada urutan)
experience_order = {'Entry': 1, 'Mid': 2, 'Senior': 3, 'Lead': 4}
df_model['experience_level'] = df_model['experience_level'].map(experience_order)

# One-Hot Encoding untuk country dan job_role (tidak ada urutan)
df_model = pd.get_dummies(df_model, columns=['country', 'job_role'])

print("Shape setelah preprocessing:", df_model.shape)

# ============================================================
# 3. SPLIT DATA (80% training, 20% testing)
# ============================================================
X = df_model.drop(target, axis=1)
y = df_model[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set : {X_train.shape}")
print(f"Testing set  : {X_test.shape}")

# ============================================================
# 4. BANGUN DAN BANDINGKAN MODEL
# ============================================================

# Model 1: Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# Model 2: Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# Perbandingan hasil
print()
print("=" * 45)
print(f"{'Model':<25} {'MAE':>8} {'R2':>8}")
print("=" * 45)
print(f"{'Linear Regression':<25} ${mean_absolute_error(y_test, lr_pred):>7,.0f} {r2_score(y_test, lr_pred):>8.4f}")
print(f"{'Random Forest':<25} ${mean_absolute_error(y_test, rf_pred):>7,.0f} {r2_score(y_test, rf_pred):>8.4f}")
print("=" * 45)

# ============================================================
# 5. FEATURE IMPORTANCE (Random Forest)
# ============================================================
print()
print("=== Top 10 Fitur Terpenting ===")
importance = pd.Series(rf.feature_importances_, index=X.columns)
print(importance.sort_values(ascending=False).head(10).round(4).to_string())

# ============================================================
# 6. SIMPAN MODEL
# ============================================================
joblib.dump(rf, 'salary_model.pkl')
joblib.dump(list(X.columns), 'model_columns.pkl')
print()
print("Model disimpan: salary_model.pkl")
print("Kolom disimpan: model_columns.pkl")

# ============================================================
# 7. CONTOH PREDIKSI
# ============================================================
print()
print("=== Contoh Prediksi ===")

# Buat satu baris data baru
sample = pd.DataFrame([{
    'experience_level': 3,        # Senior
    'experience_years': 6,
    'country_Australia': False, 'country_Brazil': False, 'country_Canada': False,
    'country_France': False, 'country_Germany': False, 'country_India': False,
    'country_Japan': False, 'country_Netherlands': False, 'country_Singapore': False,
    'country_UAE': False, 'country_UK': False, 'country_USA': True,
    'job_role_AI Engineer': False, 'job_role_Computer Vision Engineer': False,
    'job_role_Data Analyst': False, 'job_role_Data Scientist': False,
    'job_role_Machine Learning Engineer': True, 'job_role_NLP Engineer': False,
    'job_role_Research Scientist': False, 'job_role_Software Engineer AI': False
}])

prediksi = rf.predict(sample)[0]
print(f"Profil  : Senior ML Engineer, 6 tahun pengalaman, USA")
print(f"Prediksi gaji: ${prediksi:,.0f}")