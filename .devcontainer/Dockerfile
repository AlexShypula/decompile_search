# Use a specific version of the Hugging Face Transformers PyTorch GPU image
# This ensures stability and reproducibility
FROM huggingface/transformers-pytorch-gpu@sha256:8b2a367f318ab9ae2ba40c32f5f3f703fe20a0714085becfbf0ccec837d73aaf

# Set working directory
WORKDIR /workspace

# Install system dependencies including build tools and development packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    gdb \
    cmake \
    make \
    git \
    curl \
    wget \
    unzip \
    ca-certificates \
    pkg-config \
    software-properties-common \
    python3 \
    python3-pip \
    python3-dev \
    nano \
    libxtst6 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Create symlinks for python and pip to ensure they're in PATH
RUN ln -sf /usr/bin/python3 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip

# Download and install Amazon Corretto 21 JDK
RUN wget -O /tmp/amazon-corretto-21.deb https://corretto.aws/downloads/latest/amazon-corretto-21-x64-linux-jdk.deb && \
    apt-get update && \
    apt-get install -y /tmp/amazon-corretto-21.deb && \
    rm /tmp/amazon-corretto-21.deb && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Install any additional Python dependencies you might need
RUN pip install --no-cache-dir \
    black \
    jupyter \
    matplotlib \
    pandas \
    scikit-learn \
    seaborn \
    tqdm \
    ghidrecomp

# Set environment variables if needed
ENV PYTHONPATH=/workspace:${PYTHONPATH}
# Set JAVA_HOME environment variable for Amazon Corretto
ENV JAVA_HOME=/usr/lib/jvm/java-21-amazon-corretto

# Download and install Ghidra 11.3.2
RUN mkdir -p /opt/ghidra && \
    wget -q https://github.com/NationalSecurityAgency/ghidra/releases/download/Ghidra_11.3.2_build/ghidra_11.3.2_PUBLIC_20250415.zip -O /tmp/ghidra.zip && \
    unzip -q /tmp/ghidra.zip -d /opt && \
    mv /opt/ghidra_11.3.2_PUBLIC/* /opt/ghidra/ && \
    rm -rf /opt/ghidra_11.3.2_PUBLIC && \
    rm /tmp/ghidra.zip && \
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