FROM python:3.7-slim-bullseye

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYOPENGL_PLATFORM=osmesa

# Cài system dependencies
RUN apt-get update && apt-get install -y \
    build-essential cmake git \
    libboost-dev libboost-python-dev \
    libosmesa6-dev libgl1-mesa-glx libglib2.0-0 \
    libglu1-mesa libglu1-mesa-dev \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN pip install --upgrade pip setuptools wheel

# Cài PyTorch (CPU version)
RUN pip install \
    torch==1.13.1+cpu \
    torchvision==0.14.1+cpu \
    -f https://download.pytorch.org/whl/torch_stable.html

# Cài numpy, scipy, opencv, Pillow
RUN pip install \
    "numpy==1.21.6" \
    "scipy==1.7.3" \
    "opencv-python-headless==4.5.5.62" \
    "Pillow==9.5.0" \
    "scikit-learn==1.0.2"

# Cài chumpy và patch numpy compatibility
RUN pip install "chumpy==0.70" && \
    sed -i \
    -e 's/np\.bool\b/bool/g' \
    -e 's/np\.int\b/int/g' \
    -e 's/np\.float\b/float/g' \
    -e 's/np\.complex\b/complex/g' \
    -e 's/np\.object\b/object/g' \
    -e 's/np\.str\b/str/g' \
    /usr/local/lib/python3.7/site-packages/chumpy/*.py 2>/dev/null || true && \
    echo "chumpy patched OK"

# Cài pyrender + deps
# pyrender pin PyOpenGL==3.1.0 nhưng OSMesa cần 3.1.7+ → dùng --no-deps
RUN pip install "pyglet==1.5.27" "trimesh==3.22.0" && \
    pip install pyrender==0.1.45 --no-deps && \
    pip install \
        "PyOpenGL==3.1.7" \
        "PyOpenGL-accelerate==3.1.7" \
        "freetype-py" \
        "imageio" \
        "networkx"

# Cài FastAPI backend
RUN pip install \
    fastapi==0.95.2 \
    uvicorn==0.22.0 \
    python-multipart==0.0.6 \
    tensorboardX \
    pyzmq

# Build và cài psbody.mesh từ source
RUN git clone https://github.com/MPI-IS/mesh.git /tmp/mesh && \
    cd /tmp/mesh && \
    BOOST_INCLUDE_DIRS=/usr/include pip install --no-deps . && \
    rm -rf /tmp/mesh

WORKDIR /app
COPY . .
EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
