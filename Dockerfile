# Gunakan Python 3.10 slim (ringan)
FROM python:3.10-slim

# Install system dependencies untuk OpenCV
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements dulu (biar cache Docker efisien)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy semua file project
COPY . .

# Expose port (Railway akan set PORT via environment)
EXPOSE 5000

# Jalankan dengan gunicorn
CMD ["gunicorn", "--bind", "0.0.0.0:${PORT:-5000}", "app:app"]