#!/usr/bin/env python3
"""
Minimal setup script for Meeting Audio Processor application.
"""
import os
import subprocess

# Update packages and install ffmpeg
subprocess.run("sudo apt-get update -qq", shell=True)
subprocess.run("sudo apt-get install -y -qq ffmpeg", shell=True)

# Install Python dependencies
subprocess.run("pip install -q openai-whisper==20240930 pyannote.audio==3.3.2 pydub==0.25.1 gradio==5.29.0 lmdeploy==0.8.0 transformers==4.49", shell=True)

print("\n✅ Setup completed successfully!")
print("Run the application with: python app.py")
