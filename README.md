# AR(1) Time-Series Model Dashboard

A professional Dash application for exploring autoregressive (AR) models on macro/financial time-series data. Designed for decision support and model exploration, with a focus on interpretability and robustness.

## Features

- **AR(1) Model Implementation**: Pure linear regression (no ARIMA black boxes)
- **Rolling Window Estimation**: Adjustable window size for coefficient stability analysis
- **Interactive Visualizations**:
  - Original time series with one-step-ahead predictions
  - Coefficient stability over time (rolling β and α)
  - Residual analysis (time series and distribution)
  - Autocorrelation function (ACF) diagnostics
- **Scenario Analysis**: Sensitivity slider to explore "what-if" scenarios
- **Model Diagnostics**: 
  - Stationarity checks (unit root detection)
  - R² and model fit statistics
  - Residual diagnostics

## Installation

1. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the application:
```bash
python ar_dashboard.py
```

Then open your browser to `http://localhost:8050`

## Data Sources

The application attempts to load real data from:
- **yfinance**: 10-Year Treasury Yield (^TNX)

If yfinance is unavailable or data loading fails, the app automatically falls back to realistic mock data that simulates macro/financial time-series characteristics.

## Model Details

### AR(1) Specification
The model estimates:
```
y_t = α + β·y_{t-1} + ε_t
```

Where:
- `y_t`: Current period value
- `α`: Intercept
- `β`: AR coefficient (persistence parameter)
- `ε_t`: Error term

### Key Assumptions
1. **Stationarity**: Requires |β| < 1 for stationarity
2. **Linearity**: Assumes linear relationship between y_t and y_{t-1}
3. **Residual Independence**: Residuals should be uncorrelated (check ACF plot)
4. **Homoscedasticity**: Constant residual variance

## Dashboard Components

### Controls
- **Rolling Window Size**: Adjust the estimation window (30-150 periods)
- **Scenario Slider**: Change the last period's value by ±20% to see implied predictions

### Plots
1. **Time Series Plot**: Original data, AR(1) predictions, and scenario analysis
2. **Coefficient Stability**: Rolling estimates of β and α over time
3. **Residuals Analysis**: Time series and distribution of model residuals
4. **Autocorrelation Function**: Diagnostic plot for residual independence

### Statistics Panel
- Current AR coefficient (β)
- Intercept (α)
- R² (model fit)
- Scenario prediction
- Stationarity check

## Technical Notes

- Uses `sklearn.LinearRegression` for OLS estimation
- Rolling window analysis for coefficient stability
- Professional styling inspired by hedge-fund dashboards
- Modular code structure for easy extension

## License

This is a demonstration application for educational and analytical purposes.

