# Student Feedback Analysis - Ready-to-Use Project

This project analyzes Google Form feedback (`student_feedback.csv`) and produces:
- cleaned dataset (`student_feedback_clean.csv`)
- rating analysis and visualizations (PNG files in `outputs/`)
- sentiment scoring using VADER (and optional HuggingFace pipeline)
- an example Jupyter notebook to run and extend: `analysis.ipynb`
- a runnable script: `analysis.py`

## How to run (recommended)
1. Open terminal and create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # on Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Make sure `student_feedback.csv` is placed in the project root (it is already uploaded at `/mnt/data/student_feedback.csv`).
3. Run the notebook with JupyterLab:
   ```bash
   jupyter lab
   ```
   or run the script:
   ```bash
   python analysis.py
   ```

## Outputs
- `outputs/` contains charts and `student_feedback_clean.csv`.
- `student_feedback_clean.csv` is the cleaned dataset.
- `analysis.ipynb` has annotated steps and cells; open in Jupyter to run interactively.

## Notes
- VADER is used by default for sentiment (works well on short feedback). HuggingFace transformer-based sentiment code is included but commented because it downloads models the first time and requires internet.
- Edit `analysis.py` or the notebook to customize grouping columns or add advanced analyses (topic modeling, clustering).

Enjoy — if you want I can run the script now and produce the cleaned CSV + images from your uploaded CSV.
"# FUTURE_DS_03" 
