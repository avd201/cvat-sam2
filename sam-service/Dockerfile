# Build context is the repository root. Select a model with the Docker build target.
FROM scratch AS app-files
COPY sam2common /srv/sam2common
COPY sam-service/app /srv/app

FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime AS sam3.1
# The base image uses externally managed Ubuntu Python. Reuse its CUDA-enabled torch in the venv.
RUN apt-get update && apt-get install -y --no-install-recommends git python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv --system-site-packages /opt/sam31-venv
ENV PATH="/opt/sam31-venv/bin:${PATH}"
ARG SAM31_COMMIT=31cb7e624e4fe95301b1be1d4e809111593d2e45
WORKDIR /srv
COPY sam-service/requirements.txt sam-service/constraints-sam3.1.txt* ./
# SAM 3.1 also imports these packages at inference time. pkg_resources is used by the pinned builder.
RUN C=""; \
    if [ -f constraints-sam3.1.txt ]; then C="-c constraints-sam3.1.txt"; \
    else echo "WARNING: sam-service/constraints-sam3.1.txt not found (scripts/freeze_service_deps.sh)"; fi; \
    python -m pip install --no-cache-dir $C -r requirements.txt "setuptools<82" einops psutil pycocotools scipy \
    "git+https://github.com/facebookresearch/sam3.git@${SAM31_COMMIT}" \
    && python -c "from sam3.model_builder import build_sam3_multiplex_video_predictor; import torch; assert torch.version.cuda, 'CUDA PyTorch is required'"

COPY --from=app-files /srv /srv
ENV SEG_BACKEND=sam3.1 SAM31_CHECKPOINT=/checkpoints/sam3.1_multiplex.pt DEVICE=cuda
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime AS sam2-runtime
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
ARG SAM2_COMMIT=2b90b9f5ceec907a1c18123530e92e794ad901a4
WORKDIR /srv
COPY sam-service/requirements.txt sam-service/constraints.txt* ./
RUN C=""; \
    if [ -f constraints.txt ]; then C="-c constraints.txt"; \
    else echo "WARNING: sam-service/constraints.txt not found (scripts/freeze_service_deps.sh)"; fi; \
    pip install --no-cache-dir $C "git+https://github.com/facebookresearch/sam2.git@${SAM2_COMMIT}" \
    && pip install --no-cache-dir $C -r requirements.txt

COPY --from=app-files /srv /srv
ENV SEG_BACKEND=sam2 SAM2_CONFIG=configs/sam2.1/sam2.1_hiera_l.yaml SAM2_CHECKPOINT=/checkpoints/sam2.1_hiera_large.pt DEVICE=cuda
EXPOSE 8000
# Use one worker because model weights and caches are process-local.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

FROM sam2-runtime AS sam2-image
ENV SEG_BACKEND=sam2-image

FROM sam2-runtime AS fake
ENV SEG_BACKEND=fake

FROM sam2-runtime AS sam2
