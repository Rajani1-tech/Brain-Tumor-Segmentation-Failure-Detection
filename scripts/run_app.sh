#!/bin/bash
# Local-only dashboard (127.0.0.1): patient data never leaves this machine.
source ~/venvs/app/bin/activate
cd ~/Desktop/college_project/brain-tumor-vlm
streamlit run app/app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
