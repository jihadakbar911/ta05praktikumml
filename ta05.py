import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
# Impor baru untuk Langkah 5
from sklearn.tree import plot_tree
import joblib
import warnings

warnings.filterwarnings('ignore')

# -------------------------------------------------------------------
# Langkah 1 & 2: Muat, EDA, & Preprocessing
# -------------------------------------------------------------------
print("--- LANGKAH 1 & 2: Muat, EDA, & Preprocessing ---")
file_name = "diabetes.csv"
df = pd.read_csv(file_name)
print(f"Dataset {file_name} dimuat.")
if df.isnull().sum().sum() == 0:
    print("Status Data: Bersih, tidak ada nilai hilang.")
if len(df.select_dtypes(exclude=['number']).columns) == 0:
    print("Status Tipe Data: Semua kolom sudah numerik.")

# --- Simpan Plot EDA (PERBAIKAN di fmt='.2f') ---
plt.figure(figsize=(10, 8))
# Ini baris yang diperbaiki:
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f', annot_kws={"size": 8})
plt.title('Heatmap Korelasi')
plt.tight_layout()
plt.savefig('heatmap_korelasi.png')

plt.figure(figsize=(8, 5))
sns.histplot(data=df, x='Glucose', hue='Outcome', kde=True, palette='bright', multiple="stack")
plt.title('Distribusi Glukosa')
plt.tight_layout()
plt.savefig('distribusi_glukosa.png')

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x='Outcome', y='BMI', palette='pastel')
plt.title('Boxplot BMI')
plt.xticks(ticks=[0, 1], labels=['0: Non-Diabetes', '1: Diabetes'])
plt.tight_layout()
plt.savefig('boxplot_bmi.png')
print("Plot EDA (heatmap, dist_glukosa, boxplot_bmi) telah disimpan/diperbarui.")
print("--- Langkah 1 & 2 Selesai ---")

# -------------------------------------------------------------------
# Langkah 3: Pengembangan Model Decision Tree
# -------------------------------------------------------------------
print("\n--- LANGKAH 3: Pengembangan Model Decision Tree ---")
X = df.drop('Outcome', axis=1)
y = df['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print(f"Data di-split: {len(X_train)} latih, {len(X_test)} uji.")

# Model A (Overfit)
model_A = DecisionTreeClassifier(random_state=42)
model_A.fit(X_train, y_train)
joblib.dump(model_A, 'model_A_overfit.joblib')
print("Model A (Overfit) dilatih dan disimpan.")

# Model B (Pruned)
model_B = DecisionTreeClassifier(max_depth=3, random_state=42)
model_B.fit(X_train, y_train)
joblib.dump(model_B, 'model_B_pruned.joblib')
print("Model B (Pruned, max_depth=3) dilatih dan disimpan.")
print("--- Langkah 3 Selesai ---")

# -------------------------------------------------------------------
# Langkah 4: Evaluasi dan Perbandingan Model
# -------------------------------------------------------------------
print("\n--- LANGKAH 4: Evaluasi dan Perbandingan Model ---")
y_pred_A_train = model_A.predict(X_train)
y_pred_B_train = model_B.predict(X_train)
y_pred_A_test = model_A.predict(X_test)
y_pred_B_test = model_B.predict(X_test)

# --- Perbandingan Akurasi ---
print("\n--- 4a. Perbandingan Akurasi (Train vs Test) ---")
print(f"Model A (Overfit) - Akurasi Latih: {accuracy_score(y_train, y_pred_A_train):.4f}")
print(f"Model A (Overfit) - Akurasi Uji  : {accuracy_score(y_test, y_pred_A_test):.4f}")
print("--------------------------------------------------")
print(f"Model B (Pruned) - Akurasi Latih: {accuracy_score(y_train, y_pred_B_train):.4f}")
print(f"Model B (Pruned) - Akurasi Uji  : {accuracy_score(y_test, y_pred_B_test):.4f}")

# --- Laporan Evaluasi (Data Uji) ---
target_names = ['0: Non-Diabetes', '1: Diabetes']
print("\n\n--- 4b. Evaluasi Model A (Overfit) di Data UJI ---")
print(classification_report(y_test, y_pred_A_test, target_names=target_names))
print("\n--- 4c. Evaluasi Model B (Pruned) di Data UJI ---")
print(classification_report(y_test, y_pred_B_test, target_names=target_names))

# --- Visualisasi Confusion Matrix ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Perbandingan Confusion Matrix pada Data Uji', fontsize=16)
cm_A = confusion_matrix(y_test, y_pred_A_test)
sns.heatmap(cm_A, annot=True, fmt='d', cmap='Blues', ax=axes[0], xticklabels=target_names, yticklabels=target_names)
axes[0].set_title('Model A (Overfit)')
axes[0].set_xlabel('Prediksi')
axes[0].set_ylabel('Aktual')
cm_B = confusion_matrix(y_test, y_pred_B_test)
sns.heatmap(cm_B, annot=True, fmt='d', cmap='Greens', ax=axes[1], xticklabels=target_names, yticklabels=target_names)
axes[1].set_title('Model B (Pruned, max_depth=3)')
axes[1].set_xlabel('Prediksi')
axes[1].set_ylabel('Aktual')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('perbandingan_confusion_matrix.png')
print("Plot 'perbandingan_confusion_matrix.png' telah disimpan.")
print("--- Langkah 4 Selesai ---")

# -------------------------------------------------------------------
# Langkah 5: Visualisasi dan Interpretasi (Fokus pada Model B)
# -------------------------------------------------------------------
print("\n--- LANGKAH 5: Visualisasi dan Interpretasi Model B ---")

# 1. Visualisasikan Pohon (Model B)
print("--- 5a. Menyimpan Visualisasi Pohon Keputusan (Model B) ---")
plt.figure(figsize=(20, 12))  # Ukuran besar agar jelas
plot_tree(model_B,
          feature_names=X.columns,  # Nama fitur dari data X
          class_names=target_names, # Nama kelas dari target_names
          filled=True,              # Beri warna pada node
          rounded=True,             # Buat sudut node bulat
          fontsize=10)              # Ukuran font
plt.title("Visualisasi Pohon Keputusan - Model B (Pruned, max_depth=3)", fontsize=16)
plt.savefig('pohon_keputusan_model_B.png')
print("Plot 'pohon_keputusan_model_B.png' telah disimpan.")

# 2. Visualisasikan Feature Importance (Model B)
print("\n--- 5b. Menyimpan Visualisasi Feature Importance (Model B) ---")
importances = model_B.feature_importances_
feature_importance_df = pd.DataFrame({
    'Fitur': X.columns,
    'Pentingnya': importances
}).sort_values(by='Pentingnya', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Pentingnya', y='Fitur', data=feature_importance_df, palette='viridis')
plt.title('Peringkat Pentingnya Fitur (Feature Importance) - Model B')
plt.xlabel('Nilai Pentingnya')
plt.ylabel('Fitur')
plt.tight_layout()
plt.savefig('feature_importance_model_B.png')
print("Plot 'feature_importance_model_B.png' telah disimpan.")

print("\n--- Langkah 5 Selesai ---")