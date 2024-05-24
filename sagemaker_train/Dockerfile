ARG AWS_REGION

# SageMaker PyTorch image
FROM 124224456861.dkr.ecr.us-east-1.amazonaws.com/rpshah-train-pt2.1:latest

# Run custom installation of libraries
# RUN pip install xxx
# RUN apt-get update && apt-get install -y xxx
# ENV <your environment variables>
# etc....

# Remove the conda installed symlink for libcurl, which causes an error with curl.
# Fixes the following error:
# curl: /opt/conda/lib/libcurl.so.4: no version information available (required by curl)
RUN rm -f /opt/conda/lib/libcurl.so.4

ENV PATH="/opt/ml/code:${PATH}"

# this environment variable is used by the SageMaker PyTorch container to determine our user code directory.
ENV SAGEMAKER_SUBMIT_DIRECTORY /opt/ml/code

# /opt/ml and all subdirectories are utilized by SageMaker, use the /code subdirectory to store your user code.
COPY requirements.txt /opt/ml/code/requirements.txt

RUN pip install -r /opt/ml/code/requirements.txt

RUN pip uninstall triton -y
RUN git clone https://github.com/openai/triton.git
RUN cd triton/python/ && git checkout cd9c0ae5ebb1b67a56958e5bf87ffc1e720ea1af && pip install -e .
# RUN pip install git+https://github.com/NVIDIA/TransformerEngine.git

RUN pip uninstall flash-attn -y
RUN pip install flash-attn>=2.2
ENV NCCL_DEBUG=info
# RUN pip uninstall triton -y
# RUN pip install --upgrade triton

# RUN rm /opt/ml/code/setup.pyw
COPY . /opt/ml/code/
# # Prevent sagemaker from installing requirements again.
RUN rm -f /opt/ml/code/requirements.txt
RUN rm -f /opt/ml/code/setup.py

# Defines a script entrypoint 
ENV SAGEMAKER_PROGRAM open_lm/main.py
