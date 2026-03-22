# 📈 Stock Price Prediction using Deep Learning (PyTorch)

A deep learning model for predicting daily stock closing prices using a **GRU (Gated Recurrent Unit)** neural network built with PyTorch. The project features historical price analysis, future price forecasting, interactive visualizations including candlestick charts, and AI-powered market analysis using Google's Gemini 2.5 API.

---

## 🚀 Features

- **GRU-based neural network** for time-series stock price prediction
- **Autoregressive forecasting** — predict future prices beyond available data
- **Technical indicators** — Moving Averages (MA20, MA50) for trend analysis
- **Professional candlestick charts** with prediction overlays
- **Error analysis** with RMSE metrics and error bar visualizations
- **Date-range prediction** — specify custom start/end dates for predictions
- **AI Market Analysis** — Gemini 2.5 API integration for buy/sell recommendations
- **Early stopping & learning rate scheduling** to prevent overfitting

---

## 🏗️ Architecture

| Component | Details |
|---|---|
| **Model** | GRU (Gated Recurrent Unit) |
| **Layers** | 3 GRU layers + 1 Linear layer |
| **Hidden Dimension** | 64 |
| **Dropout** | 0.2 (between GRU layers) |
| **Optimizer** | Adam (lr=0.001) |
| **LR Scheduler** | ReduceLROnPlateau (factor=0.5, patience=50) |
| **Loss Function** | MSELoss |
| **Early Stopping** | Patience=100 epochs |
| **Scaler** | StandardScaler (fitted on training data only) |
| **Sequence Length** | 30 trading days |
| **Train/Test Split** | 80% / 20% (chronological) |

---

## 📊 Data

- **Source**: Yahoo Finance via `yfinance`
- **Ticker**: MSFT (Microsoft)
- **Date Range**: 2020-01-01 to 2026-03-20
- **Feature**: Close price (scaled with StandardScaler)
- **Input**: 29-day sliding windows
- **Target**: Next-day closing price

---

## 📂 Project Structure

```
Finance/
├── README.md
├── requirements.txt
└── src/
    ├── Notebook/
    │   └── Stock_price_prediction_Py-torch.ipynb  # Notebook with all cells
    ├── Future Prediction/
    │   ├── MSFT_Predicted_graph.png
    │   └── gemini_analysis.md                     # AI Market Analysis 
    └── Graphs/
        ├── image.png                              # Candlestick chart
        ├── image-1.png                            # Error bar chart
        ├── image-2.png                            # Actual vs Predicted chart
        └── image-3.png                            # Training Loss (RMSE)
```

---

## 🛠️ Installation

### Prerequisites

- Python 3.9+
- CUDA-compatible GPU (optional, for faster training)

### Dependencies

```bash
pip install torch numpy pandas matplotlib yfinance scikit-learn mplfinance google-genai
```

---

## 🚀 Usage

### Running the Script

The script is organized into `# %%` cell sections, compatible with VS Code, Jupyter, and PyCharm:

```bash
# Run the entire script
python Stock_price_prediction_improved.py

# Or open in VS Code / Jupyter and run cell-by-cell (Ctrl+Enter)
```

### Cells Overview

| Cell | Description |
|---|---|
| 1 | Imports and setup |
| 2 | Download stock data from Yahoo Finance |
| 3 | EDA & Moving Averages chart |
| 4 | Data preparation (scaling, sliding windows, train/test split) |
| 5 | GRU model definition |
| 6 | Training with LR scheduler & early stopping |
| 7 | Evaluation (RMSE for train and test sets) |
| 8 | Test set prediction chart with error plot |
| 9 | **Date-range prediction & charting** (supports future forecasting) |

| 10 | **AI Market Analysis** (Gemini 2.5 API) |

### Predicting Custom Date Ranges

Edit the variables in **Cell 9**:

```python
start_date = "2026-02-01"   # Any start date (YYYY-MM-DD)
end_date = "2026-05-01"     # Can be beyond available data!
```

- **Historical dates**: Shows actual vs predicted with error analysis
- **Future dates**: Uses autoregressive forecasting (model feeds its own predictions)

### AI Market Analysis (Cell 10)

Requires a Google Gemini API key:

1. Get a free key from [Google AI Studio](https://aistudio.google.com/apikey)
2. Set it in the script:
   ```python
   GEMINI_API_KEY = "your-api-key-here"
   ```
3. Run Cell 10 to get: trend analysis, entry/exit signals, risk assessment, and BUY/HOLD/SELL recommendation

---

## 📈 Sample Output

### Prediction Table
```
Date               Actual  Predicted      Error       Type
----------------------------------------------------------
2026-02-02     $   422.41 $   433.15 $   -10.75 Historical
2026-02-03     $   410.27 $   423.40 $   -13.13 Historical
2026-02-04     $   413.25 $   412.53 $    +0.72 Historical
2026-02-05     $   392.77 $   408.82 $   -16.05 Historical
2026-02-06     $   400.23 $   397.13 $    +3.10 Historical
2026-02-09     $   412.66 $   395.20 $   +17.46 Historical
2026-02-10     $   412.33 $   403.19 $    +9.13 Historical
2026-02-11     $   403.45 $   408.41 $    -4.97 Historical
2026-02-12     $   400.92 $   406.01 $    -5.08 Historical
2026-02-13     $   400.41 $   402.57 $    -2.16 Historical
2026-02-17     $   395.96 $   400.65 $    -4.70 Historical
2026-02-18     $   398.69 $   397.81 $    +0.88 Historical
2026-02-19     $   398.46 $   398.20 $    +0.26 Historical
2026-02-20     $   397.23 $   399.03 $    -1.80 Historical
2026-02-23     $   384.47 $   398.96 $   -14.49 Historical
2026-02-24     $   389.00 $   391.81 $    -2.81 Historical
2026-02-25     $   400.60 $   390.21 $   +10.39 Historical
2026-02-26     $   401.72 $   397.13 $    +4.59 Historical
2026-02-27     $   392.74 $   402.16 $    -9.42 Historical
2026-03-02     $   398.55 $   399.22 $    -0.67 Historical
2026-03-03     $   403.93 $   399.74 $    +4.19 Historical
2026-03-04     $   405.20 $   403.29 $    +1.91 Historical
2026-03-05     $   410.68 $   405.93 $    +4.75 Historical
2026-03-06     $   408.96 $   409.78 $    -0.82 Historical
2026-03-09     $   409.41 $   410.71 $    -1.30 Historical
2026-03-10     $   405.76 $   410.93 $    -5.17 Historical
2026-03-11     $   404.88 $   409.01 $    -4.13 Historical
2026-03-12     $   401.86 $   407.44 $    -5.58 Historical
2026-03-13     $   395.55 $   405.13 $    -9.58 Historical
2026-03-16     $   399.95 $   400.61 $    -0.66 Historical
2026-03-17     $   399.41 $   400.79 $    -1.38 Historical
2026-03-18     $   391.79 $   401.41 $    -9.62 Historical
2026-03-19     $   389.02 $   397.66 $    -8.64 Historical
2026-03-20            --- $   393.82        ---   FORECAST
2026-03-23            --- $   394.95        ---   FORECAST
2026-03-24            --- $   397.02        ---   FORECAST
2026-03-25            --- $   399.28        ---   FORECAST
2026-03-26            --- $   401.48        ---   FORECAST
2026-03-27            --- $   403.52        ---   FORECAST
2026-03-30            --- $   405.35        ---   FORECAST
2026-03-31            --- $   407.00        ---   FORECAST
2026-04-01            --- $   408.47        ---   FORECAST
2026-04-02            --- $   409.76        ---   FORECAST
2026-04-03            --- $   410.90        ---   FORECAST
2026-04-06            --- $   411.95        ---   FORECAST
2026-04-07            --- $   412.90        ---   FORECAST
2026-04-08            --- $   413.78        ---   FORECAST
2026-04-09            --- $   414.59        ---   FORECAST
2026-04-10            --- $   415.36        ---   FORECAST
2026-04-13            --- $   416.10        ---   FORECAST
2026-04-14            --- $   416.81        ---   FORECAST
2026-04-15            --- $   417.52        ---   FORECAST
2026-04-16            --- $   418.22        ---   FORECAST
2026-04-17            --- $   418.91        ---   FORECAST
2026-04-20            --- $   419.59        ---   FORECAST
2026-04-21            --- $   420.26        ---   FORECAST
2026-04-22            --- $   420.92        ---   FORECAST
2026-04-23            --- $   421.55        ---   FORECAST
2026-04-24            --- $   422.17        ---   FORECAST
2026-04-27            --- $   422.77        ---   FORECAST
2026-04-28            --- $   423.31        ---   FORECAST
2026-04-29            --- $   423.82        ---   FORECAST
2026-04-30            --- $   424.28        ---   FORECAST
2026-05-01            --- $   424.69        ---   FORECAST
```

### Visualizations

- **Actual vs Predicted** line chart with error shading
![alt text](src/Graphs/image-2.png)
- **Error bar chart** with RMSE reference line
![alt text](src/Graphs/image-1.png)
- **Candlestick chart** with prediction overlays 
![alt text](src/Graphs/image.png)

- **Training Loss (RMSE)**
![alt text](src/Graphs/image-3.png)


---

## ⚠️ Limitations

- **Autoregressive forecasts** become less accurate further into the future (errors compound)
- **Single-feature model** — uses only Close price; adding Volume or technical indicators could improve accuracy
- **No fundamental analysis** — the model only captures price patterns, not news/events
- The AI market analysis is for **educational purposes only** and should not be used as the sole basis for investment decisions

---

## 🔧 Key Improvements Over Original

1. **Fixed data leakage** — StandardScaler now fitted on training data only
2. **GRU replaces LSTM** — fewer parameters, faster training, comparable performance
3. **Dropout regularization** (0.2) between GRU layers
4. **Learning rate scheduling** — halves LR when training stalls
5. **Early stopping** — prevents overfitting with patience mechanism
6. **Autoregressive future prediction** — forecast beyond available data
7. **Candlestick chart visualization** for professional-grade analysis
8. **Gemini AI integration** for automated market insights

---

## 📜 License

This project is for educational and personal use.

---

## 🤝 Technologies Used

- **Python** — Core language
- **PyTorch** — Deep learning framework
- **yfinance** — Stock data acquisition
- **scikit-learn** — Data preprocessing (StandardScaler, RMSE)
- **matplotlib** — Charting and visualization
- **mplfinance** — Candlestick charts
- **Google Gemini API** — AI-powered market analysis
