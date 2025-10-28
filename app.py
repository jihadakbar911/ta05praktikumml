import pandas as pd
import joblib
import numpy as np
from flask import Flask, render_template, request

# Inisialisasi aplikasi Flask
app = Flask(__name__)

# Muat model terbaik kita (Model B)
model_file = 'model_B_pruned.joblib'
model = joblib.load(model_file)
print(f"Model {model_file} berhasil dimuat.")

# Muat nama-nama kolom dari dataset (untuk debugging/referensi)
# Ini adalah 8 fitur yang diharapkan oleh model
try:
    df = pd.read_csv('diabetes.csv')
    X = df.drop('Outcome', axis=1)
    model_columns = list(X.columns)
    print(f"Fitur yang diharapkan model: {model_columns}")
except Exception as e:
    print(f"Peringatan: Tidak dapat memuat diabetes.csv untuk nama kolom. Error: {e}")
    # Jika file csv tidak ada, kita hardcode saja
    model_columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                     'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

# Definisikan rute untuk halaman utama (/)
@app.route('/')
def home():
    # Hanya tampilkan halaman HTML-nya
    return render_template('index.html')

# Definisikan rute untuk memproses prediksi (/predict)
@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # 1. Ambil semua data dari formulir
            # request.form.values() mengambil SEMUA input dari form secara berurutan
            form_data = [float(x) for x in request.form.values()]
            
            # 2. Ubah data menjadi numpy array
            # Kita perlu mengubahnya menjadi 2D array ([[]]) karena model mengharapkannya
            final_features = [np.array(form_data)]
            
            # 3. Lakukan prediksi
            prediction_raw = model.predict(final_features)
            prediction_proba_raw = model.predict_proba(final_features)
            
            # 4. Siapkan output
            prediction_value = prediction_raw[0]
            
            if prediction_value == 1:
                prediction_text = 'Pasien Diprediksi: 1 (Berisiko Diabetes)'
                # Ambil probabilitas kelas 1 (Diabetes)
                probability = prediction_proba_raw[0][1] * 100
            else:
                prediction_text = 'Pasien Diprediksi: 0 (Tidak Berisiko Diabetes)'
                # Ambil probabilitas kelas 0 (Non-Diabetes)
                probability = prediction_proba_raw[0][0] * 100
            
            output_text = f"{prediction_text}\nKeyakinan Model: {probability:.2f}%"

            # 5. Kembalikan ke halaman yang sama, tapi dengan hasil prediksi
            return render_template('index.html', prediction_result=output_text)
        
        except Exception as e:
            error_message = f"Terjadi kesalahan: {e}"
            return render_template('index.html', prediction_result=error_message)

# Jalankan aplikasi
if __name__ == "__main__":
    # Ganti port jika 5000 sudah terpakai
    app.run(debug=True, port=5000)