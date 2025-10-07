# House Price Prediction - Regression Project

Tools used: Python, Pandas, scikit-learn, Matplotlib

## Project structure
- `data/house_prices.csv` : synthetic dataset (included)
- `src/train.py` : training script (trains Linear Regression and Random Forest, saves models and plots to `outputs/`)
- `src/predict.py` : sample prediction script
- `outputs/` : will contain saved models and generated plots
- `notebook.ipynb` : worked notebook version
- `requirements.txt` : Python dependencies
- `demo_instructions.md` : how to create a demo video and upload to LinkedIn

## How to run
1. Create a virtual environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate    # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```
2. Train models and generate outputs:
```bash
python src/train.py
```
3. Run the example prediction:
```bash
python src/predict.py
```

## Notes for submission
- A demo video is required. See `demo_instructions.md` for recommended steps and a placeholder for the LinkedIn URL in your final submission.
- If you want to use a real dataset, replace `data/house_prices.csv` with your dataset with the same column names:
  - `size_sqft`, `num_rooms`, `location`, `age_years`, `price`

