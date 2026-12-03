#!/bin/bash
# Runs under set -u: every declared input needs a ${VAR:-default} fallback if you read it here.
# `python` is the Tamarind SDK environment (Python 3.11); train.py starts the ProteusAI worker in its own Python 3.8 environment.
set -euo pipefail
cd /app
python train.py
