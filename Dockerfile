# OPTIONAL container build. Native Windows is simpler for a single-user GPU app
# (see README). Use this only if you specifically want Docker.
#
# On Windows this requires: Docker Desktop with the WSL2 backend + the
# NVIDIA Container Toolkit, then run with:  docker run --gpus all -p 8000:8000 ...
FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .

# PyTorch with CUDA 12.8 (Blackwell / sm_120) first, then the rest.
RUN pip3 install --break-system-packages --no-cache-dir \
        torch torchvision --index-url https://download.pytorch.org/whl/cu128 && \
    pip3 install --break-system-packages --no-cache-dir -r requirements.txt

COPY . .
ENV ADMIN_PASSWORD=changeme
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
