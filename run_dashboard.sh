#!/bin/bash
# Script to launch the Explainable Depression Risk Detection Dashboard
cd "$(dirname "$0")"
export HOME="$PWD"
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "Starting Streamlit Research Dashboard..."
echo "Open in your browser: http://localhost:8501"
./.venv/bin/streamlit run app/app.py --server.port 8501
