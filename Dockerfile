# SageMaker PyTorch image
# FROM 763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training:2.0.1-gpu-py310-cu118-ubuntu20.04-sagemaker
FROM nvcr.io/nvidia/pytorch:23.04-py3

# Remove the conda installed symlink for libcurl, which causes an error with curl.
# Fixes the following error:
# curl: /opt/conda/lib/libcurl.so.4: no version information available (required by curl)
# RUN rm /opt/conda/lib/libcurl.so.4

ENV PATH="/opt/ml/code:${PATH}"
ENV PYTHONPATH="/opt/ml/code:${PYTHONPATH}"
# ENV PYTHONPATH="/opt/ml/code/external/kiji:${PYTHONPATH}"
# ENV PYTHONPATH="/opt/ml/code/external/kiji/eval:${PYTHONPATH}"
# ENV PYTHONPATH="/opt/ml/code/external/kiji/eval/lm_eval:${PYTHONPATH}"

# this environment variable is used by the SageMaker PyTorch container to determine our user code directory.
ENV SAGEMAKER_SUBMIT_DIRECTORY /opt/ml/code

# /opt/ml and all subdirectories are utilized by SageMaker, use the /code subdirectory to store your user code.
COPY . /opt/ml/code/

# Install nightly PyTorch for CUDA 12.1
# RUN pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu121
# RUN pip install -U ninja packaging
# RUN pip install --upgrade flash-attn --no-build-isolation
RUN pip install git+https://github.com/NVIDIA/TransformerEngine.git@stable
RUN pip install --no-deps -r /opt/ml/code/requirements.txt
RUN pip install wandb

RUN curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
RUN unzip awscliv2.zip
RUN ./aws/install
RUN rm -rf awscliv2.zip aws

RUN rm /opt/ml/code/requirements.txt

# Defines a script entrypoint 
ENV SAGEMAKER_PROGRAM open_lm/main.py
