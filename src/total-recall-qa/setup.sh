# Usage:
# source setup.sh .venv-vllm   # Python 3.12 + vLLM environment
# source setup.sh              # Original .venv environment
#
# Note: The environment must be created before running this script.

#!/bin/bash

# Personal project directory
export COURSE="/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER"

# Configure caches and temporary storage
export PIP_CACHE_DIR="$COURSE/cache/pip"
export HF_HOME="$COURSE/cache/huggingface"
export TMPDIR="$COURSE/tmp"

# uv configuration for Python 3.12 / vLLM
export UV_CACHE_DIR="$COURSE/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$COURSE/.local/uv-python"

mkdir -p "$COURSE" "$PIP_CACHE_DIR" "$HF_HOME" "$TMPDIR" \
         "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR"

# Select environment (default: original .venv)
ENV_NAME="${1:-.venv}"
ENV_PATH="$COURSE/$ENV_NAME"

if [ ! -f "$ENV_PATH/bin/activate" ]; then
    echo "Environment not found: $ENV_PATH"
    echo "Create the virtual environment before running setup.sh."
    return 1 2>/dev/null || exit 1
fi

# Activate environment
source "$ENV_PATH/bin/activate"
cd "$COURSE"

echo "=================================="
echo "IR Project Environment Ready!"
echo "=================================="
echo "Directory: $COURSE"
echo "Python: $(which python)"
echo "Python version: $(python --version)"
echo "Virtual environment: $VIRTUAL_ENV"
echo "=================================="
