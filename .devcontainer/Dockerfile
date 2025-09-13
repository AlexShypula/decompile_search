# Use a specific version of the Hugging Face Transformers PyTorch GPU image
# This ensures stability and reproducibility
FROM huggingface/transformers-pytorch-gpu@sha256:8b2a367f318ab9ae2ba40c32f5f3f703fe20a0714085becfbf0ccec837d73aaf

# Set working directory
WORKDIR /workspace

# Cache stuff
RUN rm -f /etc/apt/apt.conf.d/docker-clean

# Install system dependencies including build tools and development packages
RUN --mount=type=cache,target=/var/cache/apt \
    apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    gdb \
    cmake \
    make \
    git \
    git-lfs \
    curl \
    wget \
    unzip \
    ca-certificates \
    pkg-config \
    software-properties-common \
    python3 \
    libncurses5-dev \
    libncursesw5-dev \
    libreadline-dev \
    python3-pip \
    python3-dev \
    clang-format \
    nano \
    jq \
    libxtst6 \
    tmux \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Create symlinks for python and pip to ensure they're in PATH
RUN ln -sf /usr/bin/python3 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip

# Download and install Amazon Corretto 21 JDK
RUN --mount=type=cache,target=/var/cache/wget \
    wget -c -O /var/cache/wget/amazon-corretto-21.deb https://corretto.aws/downloads/latest/amazon-corretto-21-x64-linux-jdk.deb && \
    apt-get update && \
    apt-get install -y /var/cache/wget/amazon-corretto-21.deb && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Install any additional Python dependencies you might need
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
    black \
    jupyter \
    matplotlib \
    hjson \
    pandas \
    scikit-learn \
    seaborn \
    tqdm \
    ghidrecomp \
    editdistance \
    dotenv \
    hf_xet \
    zstandard

# Set environment variables if needed
ENV PYTHONPATH=/workspace:${PYTHONPATH}
# Set JAVA_HOME environment variable for Amazon Corretto
ENV JAVA_HOME=/usr/lib/jvm/java-21-amazon-corretto

# Download and install Ghidra 11.3.2
RUN --mount=type=cache,target=/var/cache/wget \
    mkdir -p /opt/ghidra && \
    wget -c -O /var/cache/wget/ghidra_11.3.2_PUBLIC_20250415.zip https://github.com/NationalSecurityAgency/ghidra/releases/download/Ghidra_11.3.2_build/ghidra_11.3.2_PUBLIC_20250415.zip && \
    unzip -q /var/cache/wget/ghidra_11.3.2_PUBLIC_20250415.zip -d /opt && \
    mv /opt/ghidra_11.3.2_PUBLIC/* /opt/ghidra/ && \
    rm -rf /opt/ghidra_11.3.2_PUBLIC && \
    chmod +x /opt/ghidra/ghidraRun

ENV GHIDRA_INSTALL_DIR=/opt/ghidra

# Create a non-root user with sudo access (optional but recommended for VSCode devcontainers)
ARG USERNAME=vscode
ARG USER_UID=1000
ARG USER_GID=$USER_UID

# Create the user if it doesn't already exist
RUN if ! id -u $USERNAME > /dev/null 2>&1; then \
    groupadd --gid $USER_GID $USERNAME && \
    useradd -s /bin/bash --uid $USER_UID --gid $USER_GID -m $USERNAME && \
    apt-get update && \
    apt-get install -y sudo && \
    echo $USERNAME ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/$USERNAME && \
    chmod 0440 /etc/sudoers.d/$USERNAME; \
    fi

# Set default user (optional)
USER $USERNAME

# CMD will be overridden by devcontainer.json
CMD ["/bin/bash"]