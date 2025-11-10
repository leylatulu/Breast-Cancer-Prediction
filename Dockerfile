# 1. Temel Katman: Python 3.9'un hafif bir versiyonunu kullan
# (venv'de kullandığımız Python sürümüyle aynı olması iyidir)
FROM python:3.11-slim

# 2. Çalışma Dizini: Container içinde /app adında bir klasör oluştur
WORKDIR /app

# 3. Bağımlılıkları Yönetme (En Verimli Yol)
# Önce SADECE requirements.txt dosyasını kopyala
COPY requirements.txt .

# 4. Bağımlılıkları Kur
# requirements.txt'deki her şeyi (fastapi, uvicorn, sklearn vb.) kur
RUN pip install --no-cache-dir -r requirements.txt

# 5. Proje Dosyalarını Kopyala
# Geri kalan tüm dosyaları (main.py, .pkl dosyaları) /app klasörüne kopyala
COPY . .

# 6. Port Bilgisi
# API'mizin 8000 portunda çalışacağını Docker'a bildiriyoruz
EXPOSE 8000

# 7. Başlangıç Komutu
# Container çalıştığında 'main.py' içindeki 'app' objesini 
# 8000 portunda ve dışarıya açık (0.0.0.0) şekilde başlat
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]