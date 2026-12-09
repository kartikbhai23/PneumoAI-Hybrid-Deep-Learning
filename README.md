# PneumoAI-Hybrid-Deep-Learning v2.0.0

## Streamlit interface

Install dependencies with `uv sync`, then double-click `start_streamlit.cmd`.
Alternatively run `.venv\Scripts\python.exe -m streamlit run streamlit_app.py`.
Open http://127.0.0.1:8501. This separate interface loads the existing model
directly and includes image upload, predictions, Grad-CAM, report download and
performance metrics. It does not require the FastAPI server to be running.

The original FastAPI interface remains available through `start.cmd` on port 8000.

Both interfaces display Grad-CAM for every prediction: blue shades for NORMAL,
and the existing blue–cyan–green–yellow–red scale for PNEUMONIA. Overlays
preserve the uploaded X-ray's aspect ratio (up to 1024 pixels per side).
Streamlit also offers a PNG download.
Colours show relative model activation for the predicted class, not infection
extent. The NORMAL colour scale intentionally contains no yellow or red.
A flat activation map leaves the X-ray untinted.

Streamlit's source watcher is disabled in `.streamlit/config.toml` to avoid its
`torch.classes.__path__` inspection error. Restart Streamlit after code changes.
Use the launcher above to select the project's virtual environment instead of
the Anaconda installation.
