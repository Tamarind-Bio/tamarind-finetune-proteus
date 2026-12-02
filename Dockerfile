# UNBUILT. Adapted from public sources and never built or run here (no Docker or GPU in the conversion environment): every line is a
# plan to verify. The ProteusAI half follows the recipe Tamarind's built-in image uses (its conda environment, captured from a working
# machine); the SDK half is new.
#
# Two interpreters, on purpose:
#   * /opt/conda/envs/proteusAI : Python 3.8 + torch 2.4.1, from ProteusAI's own environment.yml at the pinned commit. Runs the library
#     (worker_proteus.py). Left as upstream built it: moving it to a newer Python would change torch, scikit-learn and numpy under a
#     random forest whose numbers this tool reports, and was not tested.
#   * /opt/conda/envs/tmsdk     : Python 3.11 + the Tamarind SDK (needs Python 3.10 or newer). Runs train.py, which starts the worker.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends git wget curl ca-certificates build-essential patch \
    && rm -rf /var/lib/apt/lists/*

# Miniforge (conda-forge's installer: no Anaconda terms-of-service gate), pinned release.
RUN curl -fsSL https://github.com/conda-forge/miniforge/releases/download/26.9.4-2/Miniforge3-26.9.4-2-Linux-x86_64.sh -o /tmp/mf.sh \
    && bash /tmp/mf.sh -b -p /opt/conda && rm /tmp/mf.sh
ENV PATH=/opt/conda/bin:$PATH

# --- ProteusAI at the pinned commit, with the fold-events patch -----------------------------------------------------------------
# jonfunk21/ProteusAI b4584dc9c64334ac0cf5e8f9fee54878aa1fb735 (MIT). patches/fold_events.patch adds one hook to the cross-validation
# loop so each fold's validation R2 reaches the training script; it removes nothing.
RUN git clone https://github.com/jonfunk21/ProteusAI.git /opt/ProteusAI \
    && git -C /opt/ProteusAI checkout b4584dc9c64334ac0cf5e8f9fee54878aa1fb735
COPY patches/fold_events.patch /tmp/fold_events.patch
RUN git -C /opt/ProteusAI apply /tmp/fold_events.patch && rm /tmp/fold_events.patch

# environment.yml edits (the same ones the built-in image makes): CUDA wheels for the PyG extensions instead of CPU, no `anaconda`
# channel (conda-forge's installer has no `tos` subcommand), and an explicit pytorch-cuda=12.4 so a solver change cannot flip to the
# CPU build.
RUN sed -i 's|torch-2.4.1+cpu.html|torch-2.4.1+cu124.html|' /opt/ProteusAI/environment.yml \
    && sed -i '/- anaconda$/d' /opt/ProteusAI/environment.yml \
    && sed -i '/^  - pytorch=2.4.1$/a\  - pytorch-cuda=12.4' /opt/ProteusAI/environment.yml
RUN cd /opt/ProteusAI && conda env create -f environment.yml && conda clean -afy
# pip picks the CPU torch-scatter wheel on the first pass; force the CUDA one (--no-deps: a dependency bump breaks the compiled stack).
RUN conda run -n proteusAI pip install --no-deps --force-reinstall torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.4.1+cu124.html
RUN conda run -n proteusAI python -c "import torch, proteusAI; print('torch', torch.__version__, 'cuda', torch.version.cuda); \
assert torch.version.cuda, 'CPU-only torch'; print('proteusAI', proteusAI.__version__)"

# --- ESM2 weights, baked: the library embeds with esm2_650M, and the 8M model is what the tests use -------------------------------
# fair-esm downloads from dl.fbaipublicfiles.com into TORCH_HOME; outside /app, and the runtime has no network.
ENV TORCH_HOME=/opt/torch
RUN conda run -n proteusAI python -c "import esm; esm.pretrained.esm2_t33_650M_UR50D(); esm.pretrained.esm2_t6_8M_UR50D()"

# --- the Tamarind SDK, in its own Python 3.11 environment -------------------------------------------------------------------------
# The SDK comes from a tarball of the pinned commit (PyPI 0.7.1 lacks tm.log_dataset and @tm.splitter).
RUN conda create -y -p /opt/conda/envs/tmsdk python=3.11 pip && conda clean -afy
RUN /opt/conda/envs/tmsdk/bin/python -m pip install https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz
# `python` (run.sh) is the SDK interpreter; the worker is started by its absolute path.
ENV PATH=/opt/conda/envs/tmsdk/bin:$PATH \
    PROTEUS_PYTHON=/opt/conda/envs/proteusAI/bin/python

WORKDIR /app
COPY . /app
RUN python -c "import tamarind, tm_track; print('sdk ok')" \
    && $PROTEUS_PYTHON -c "import proteusAI, sys; sys.path.insert(0, '/app'); print('worker env ok', sys.version.split()[0])" \
    && grep -q _tamarind_fold_event /opt/ProteusAI/src/proteusAI/Model/model.py
