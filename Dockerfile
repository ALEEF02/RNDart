FROM python:3.11-slim

WORKDIR /app

# System deps: OpenCV + Pillow + friends
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libjpeg-dev \
    zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps in a cache-friendly layer
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Now copy the app code (changes here won't invalidate the pip layer)
COPY . .

ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["python", "app.py"]
