# First, cleanup any partial Anaconda installation
rm -rf ~/anaconda3

# Set locale to avoid Unicode issues
export LC_ALL=C.UTF-8
export LANG=C.UTF-8

# Download and install Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh
bash ~/miniconda.sh -b -p ~/miniconda
rm ~/miniconda.sh

# Add Miniconda to PATH
echo 'export PATH="$HOME/miniconda/bin:$PATH"' >> ~/.bashrc
export PATH="$HOME/miniconda/bin:$PATH"

# Initialize conda for your shell
eval "$(~/miniconda/bin/conda shell.bash hook)"
conda init bash
source ~/.bashrc

# Create Python 3.10 environment
conda create -n ai_research python=3.10 -y

# Install compiler toolchain FIRST (prevents vLLM compilation errors)
conda install gcc_linux-64 gxx_linux-64 -c conda-forge -y


# Activate environment
eval "$(~/miniconda/bin/conda shell.bash hook)"
conda activate ai_research

# Install PyTorch with GPU support
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y

# # Install NVML library matching your driver (prevents NVML version mismatch)
# pip install nvidia-ml-py==12.560.30

# Install Hugging Face and basic AI research libraries
pip install vllm
pip install "transformers<4.54.0"
pip install datasets tokenizers accelerate wandb trl
pip install scikit-learn pandas matplotlib jupyter jupyterlab
pip install ipykernel
pip install evaluate sentencepiece sacremoses
pip install bitsandbytes deepspeed peft optimum
pip install einops
pip install nltk spacy
python -m spacy download en_core_web_sm
pip install wandb mlflow
pip install tqdm requests pillow ipywidgets zstandard
pip install editdistance datasets pytest joblib vllm gpustat


# Fix NVML symlink (add this at the end)
# sudo rm -f /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1
# sudo ln -s libnvidia-ml.so.560.35.05 /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1

python -m ipykernel install --user --name=ai_research --display-name="Python (ai_research)"