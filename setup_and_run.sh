#!/bin/bash
set -e

echo "================================================================"
echo " CS197: BẮT ĐẦU CÀI ĐẶT MÔI TRƯỜNG & CHẠY MVP VJEPA2 + DIFFUSION "
echo "================================================================"

# 1. Tạo môi trường Conda (nếu chưa có)
# Kết hợp requirements từ cả 2 repo. Ta dùng Python 3.10 tương thích tốt với cả DP và VJEPA
ENV_NAME="vjepa_dp_mvp"

if conda info --envs | grep -q $ENV_NAME; then
    echo "Môi trường $ENV_NAME đã tồn tại."
else
    echo "Đang tạo môi trường Conda: $ENV_NAME (Python 3.10)..."
    conda create -y -n $ENV_NAME python=3.10
fi

# Activate environment (source instead of conda activate for bash scripts)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $ENV_NAME

echo "Đang cài đặt các thư viện lõi..."
# Cài đặt PyTorch với CUDA (điều chỉnh tuỳ theo version CUDA máy bạn, đây là lệnh chuẩn)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Các thư viện từ Diffusion Policy & VJEPA 2
echo "Cài đặt Dependencies cho V-JEPA 2..."
pip install timm einops decord transformers

echo "Cài đặt Dependencies cho Diffusion Policy..."
pip install zarr numpy==1.24.4 diffusers av wandb

# Optional: Cài thêm các thư viện môi trường ngách nếu bạn muốn chạy thật với PushT Simulator
# pip install gym==0.21.0 pygame pymunk shapely

echo "================================================================"
echo " ĐÃ CÀI ĐẶT XONG. BẮT ĐẦU CHẠY DRY-RUN KIẾN TRÚC MVP "
echo "================================================================"

# Chạy test kiến trúc tích hợp
echo ">>> BƯỚC 1: Ráp nối V-JEPA 2 và 1D U-Net Diffusion Expert"
python mvp_model.py

# Chạy test data loader và training loop
echo ">>> BƯỚC 2: Huấn luyện MVP trên Mock PushT Dataset"
python train_mvp.py

echo "================================================================"
echo "🚀 HOÀN TẤT MVP! BẠN ĐÃ SẴN SÀNG ĐỂ TRAIN TRÊN DATA PUSHT THẬT! "
echo "================================================================"
