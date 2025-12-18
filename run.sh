#!/bin/bash

# Quick start script for AR Dashboard

echo "Starting AR(1) Time-Series Model Dashboard..."
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "Installing dependencies..."
    source venv/bin/activate
    pip install -r requirements.txt
else
    source venv/bin/activate
fi

echo ""
echo "Launching dashboard..."
echo "Open your browser to: http://localhost:8050"
echo ""

python ar_dashboard.py

