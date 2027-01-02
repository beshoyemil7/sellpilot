# SellPilot AI

A sales analytics web app with deep learning models built in PyTorch. It helps an online seller follow sales, understand customers, forecast daily revenue and estimate who will buy again.

Built as a Deep Learning course team project.

## Features

- **Dashboard:** summary figures, top countries and top categories
- **Sales forecasting:** daily revenue forecast with a PyTorch MLP
- **Purchase prediction:** probability that a customer will buy again
- **Customer segmentation:** K-Means on RFM values (Champions, Loyal, Occasional, Low value)
- **Customer and order management** through a REST API
- **Model evaluation:** test metrics compared with simple baselines

## Tech stack

| Layer | Tools |
|---|---|
| Models | PyTorch, scikit-learn, pandas, NumPy |
| Backend | FastAPI, SQLAlchemy, SQLite or PostgreSQL |
| Frontend | React, Vite, Chart.js |

## Getting started

### Requirements

- Python 3
- Node.js 18+
- The [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) dataset as a single CSV file, with the columns `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country`

### 1. Backend

```bash
git clone https://github.com/beshoyemil7/sellpilot.git
cd sellpilot/backend
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

### 2. Load the data and train the models

One command cleans the data, fills the database, builds the customer segments and trains both models:

```bash
python -m scripts.setup_data path/to/online_retail_II.csv
```

Add `--reset` to erase the existing tables and load again.

### 3. Run the API

```bash
uvicorn app.main:app --reload
```

- API: http://127.0.0.1:8000
- Interactive docs: http://127.0.0.1:8000/docs

### 4. Run the frontend

In a second terminal, from the project root:

```bash
cd Frontend
npm install
npm run dev
```

Open http://localhost:5173. To use a different API address, set `VITE_API_URL` in `Frontend/.env`.

### Database

SQLite is used by default, with no setup. To use PostgreSQL, create `backend/.env`:

```env
DB_USER=your_user
DB_PASSWORD=your_password
DB_HOST=localhost
DB_PORT=5432
DB_NAME=sellpilot
```

## Models

### Sales forecasting

- **Input (11 values):** sales of the previous 7 days, plus sine and cosine of the weekday and month
- **Network:** two hidden layers with ReLU and one output
- **Training:** MSE loss, Adam, early stopping
- **Split:** chronological, 70% train, 15% validation, 15% test
- **Baseline:** sales on the same weekday one week earlier

### Purchase prediction

- **Input:** `Recency`, `Frequency`, `Monetary`, `AvgOrderValue`, `TotalQuantity`, `ProductDiversity`
- **Network:** MLP with a weighted binary cross-entropy loss for class imbalance
- **Split:** time-based, training on older snapshots and testing on the newest
- **Baseline:** balanced logistic regression

For both models, the setup script tries two layer sizes and two learning rates, then keeps the best run on the validation set. Results appear in the Models page of the app.

## API overview

All routes below start with `/api`.

| Route | Purpose |
|---|---|
| `/customers`, `/orders` | Create, read, update, delete |
| `/dashboard/summary` | Dashboard figures |
| `/sales/daily`, `/sales/summary`, `/sales/forecast` | Sales history and forecast |
| `/sales/top-states`, `/sales/top-categories` | Rankings |
| `/segments`, `/insights` | Customer segments and insights |
| `/predictions/purchase` | Purchase probability (POST) |
| `/models/status`, `/evaluation` | Model availability and metrics |

## Project structure

```text
sellpilot/
├── backend/        FastAPI app, database models, setup scripts
├── Frontend/       React app
├── src/            Purchase model: features, training, prediction
├── Dataset/        Olist CSV files (earlier version of the project)
├── tests/          Tests for the purchase model
├── results/        Saved results from the earlier version
└── *.ipynb         Experiment notebooks
```

## Note on earlier work

The first version of this project used the Brazilian Olist dataset. The notebooks, `Dataset/` and `EVALUATION_REPORT.md.txt` describe that version. The app now uses Online Retail II, so those numbers do not apply to the current models.

## Limitations

- Forecasts use only past sales and calendar information, not promotions or holidays.
- The models are for coursework and have not been validated for real business decisions.
