"""
AR(1) Time-Series Model Dashboard
A Dash application for exploring autoregressive models on macro/financial time-series data.
Designed for decision support and model exploration, not forecasting accuracy.
"""

import dash
from dash import dcc, html, Input, Output
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Try to import yfinance for real data, fallback to mock data
try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False

# External stylesheet for professional styling
external_stylesheets = ['https://codepen.io/chriddyp/pen/bWLwgP.css']

app = dash.Dash(__name__, external_stylesheets=external_stylesheets)
app.title = "AR(1) Time-Series Model Dashboard"

# ============================================================================
# DATA LOADING FUNCTIONS
# ============================================================================

def load_mock_data():
    """
    Generate mock macro/financial time-series data.
    Simulates CPI inflation or Treasury yield with realistic characteristics.
    """
    np.random.seed(42)
    n_periods = 200
    dates = pd.date_range(start='2010-01-01', periods=n_periods, freq='M')
    
    # Generate AR(1) process: y_t = α + β*y_{t-1} + ε_t
    alpha = 0.1  # intercept
    beta = 0.85  # AR coefficient (persistence)
    sigma = 0.3  # noise standard deviation
    
    y = np.zeros(n_periods)
    y[0] = 2.5  # initial value
    
    for t in range(1, n_periods):
        epsilon = np.random.normal(0, sigma)
        y[t] = alpha + beta * y[t-1] + epsilon
    
    # Add some trend and seasonality for realism
    trend = np.linspace(0, 0.5, n_periods)
    seasonal = 0.2 * np.sin(2 * np.pi * np.arange(n_periods) / 12)
    y = y + trend + seasonal
    
    df = pd.DataFrame({
        'date': dates,
        'value': y
    })
    df.set_index('date', inplace=True)
    return df

def load_treasury_data():
    """
    Load 10-Year Treasury yield data from yfinance.
    Falls back to mock data if unavailable.
    """
    if not HAS_YFINANCE:
        return load_mock_data()
    
    try:
        # Fetch 10-Year Treasury yield (^TNX)
        ticker = yf.Ticker("^TNX")
        df = ticker.history(period="10y", interval="1mo")
        
        if df.empty:
            return load_mock_data()
        
        # Use Close price as the yield
        df = df[['Close']].rename(columns={'Close': 'value'})
        df.index.name = 'date'
        df = df.resample('M').last()  # Resample to monthly
        
        # Remove NaN values
        df = df.dropna()
        
        if len(df) < 50:  # Need sufficient data
            return load_mock_data()
        
        return df
    
    except Exception as e:
        print(f"Error loading Treasury data: {e}")
        return load_mock_data()

# ============================================================================
# AR MODEL FUNCTIONS
# ============================================================================

def fit_ar1_model(y, window_size=None):
    """
    Fit AR(1) model: y_t = α + β*y_{t-1} + ε_t
    Uses OLS regression via sklearn.
    
    Parameters:
    -----------
    y : array-like
        Time series data
    window_size : int, optional
        If provided, uses only the last window_size observations
    
    Returns:
    --------
    dict with keys: 'alpha' (intercept), 'beta' (AR coefficient), 
                    'predictions', 'residuals', 'r_squared'
    """
    y = np.array(y).flatten()
    
    if window_size is not None and window_size < len(y):
        y = y[-window_size:]
    
    if len(y) < 3:
        return {
            'alpha': 0, 'beta': 0, 'predictions': np.array([]),
            'residuals': np.array([]), 'r_squared': 0
        }
    
    # Create lagged variable: X = y_{t-1}, y = y_t
    X = y[:-1].reshape(-1, 1)
    y_target = y[1:]
    
    # Fit linear regression
    model = LinearRegression()
    model.fit(X, y_target)
    
    # Get predictions
    predictions = model.predict(X)
    
    # Calculate residuals
    residuals = y_target - predictions
    
    # Calculate R-squared
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_target - np.mean(y_target)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    return {
        'alpha': model.intercept_,
        'beta': model.coef_[0],
        'predictions': predictions,
        'residuals': residuals,
        'r_squared': r_squared
    }

def rolling_ar1_coefficients(y, window_size=60):
    """
    Calculate rolling AR(1) coefficients over time.
    
    Parameters:
    -----------
    y : array-like
        Time series data
    window_size : int
        Rolling window size
    
    Returns:
    --------
    DataFrame with columns: 'beta', 'alpha', 'date'
    """
    y = np.array(y).flatten()
    dates = pd.date_range(start='2010-01-01', periods=len(y), freq='M')
    
    results = []
    
    for i in range(window_size, len(y)):
        window_data = y[i-window_size:i]
        model_result = fit_ar1_model(window_data)
        
        results.append({
            'date': dates[i],
            'beta': model_result['beta'],
            'alpha': model_result['alpha']
        })
    
    return pd.DataFrame(results)

def calculate_autocorrelation(residuals, max_lag=10):
    """
    Calculate autocorrelation function for residuals.
    
    Parameters:
    -----------
    residuals : array-like
        Model residuals
    max_lag : int
        Maximum lag to calculate
    
    Returns:
    --------
    dict with 'lags' and 'acf' (autocorrelation values)
    """
    residuals = np.array(residuals).flatten()
    n = len(residuals)
    
    if n < max_lag + 1:
        max_lag = n - 1
    
    lags = list(range(0, max_lag + 1))
    acf = []
    
    for lag in lags:
        if lag == 0:
            acf.append(1.0)
        else:
            # Calculate autocorrelation at lag
            corr = np.corrcoef(residuals[:-lag], residuals[lag:])[0, 1]
            acf.append(corr if not np.isnan(corr) else 0)
    
    return {'lags': lags, 'acf': acf}

# ============================================================================
# DASH APP LAYOUT
# ============================================================================

# Load data
df = load_treasury_data()
data_values = df['value'].values
data_dates = df.index

app.layout = html.Div([
    # Header
    html.Div([
        html.H1("AR(1) Time-Series Model Dashboard", 
                style={'textAlign': 'center', 'color': '#1f2937', 
                       'marginBottom': '10px', 'fontWeight': '600'}),
        html.P("Autoregressive Model Analysis for Macro/Financial Time-Series",
               style={'textAlign': 'center', 'color': '#6b7280', 
                      'marginBottom': '30px', 'fontSize': '16px'})
    ], style={'backgroundColor': '#f9fafb', 'padding': '20px', 
              'borderBottom': '2px solid #e5e7eb'}),
    
    # Controls Panel
    html.Div([
        html.Div([
            html.Label("Rolling Window Size:", 
                      style={'fontWeight': '600', 'marginBottom': '5px', 
                             'color': '#374151'}),
            dcc.Slider(
                id='window-slider',
                min=30,
                max=min(150, len(data_values) - 10),
                value=60,
                marks={i: str(i) for i in range(30, min(150, len(data_values) - 10) + 1, 30)},
                step=5,
                tooltip={"placement": "bottom", "always_visible": True}
            )
        ], style={'width': '48%', 'display': 'inline-block', 'padding': '20px',
                  'backgroundColor': 'white', 'margin': '10px', 'borderRadius': '8px',
                  'boxShadow': '0 1px 3px rgba(0,0,0,0.1)'}),
        
        html.Div([
            html.Label("Scenario: Change Last Period by X%", 
                      style={'fontWeight': '600', 'marginBottom': '5px', 
                             'color': '#374151'}),
            dcc.Slider(
                id='scenario-slider',
                min=-20,
                max=20,
                value=0,
                marks={i: f'{i}%' for i in range(-20, 21, 5)},
                step=1,
                tooltip={"placement": "bottom", "always_visible": True}
            )
        ], style={'width': '48%', 'display': 'inline-block', 'padding': '20px',
                  'backgroundColor': 'white', 'margin': '10px', 'borderRadius': '8px',
                  'boxShadow': '0 1px 3px rgba(0,0,0,0.1)'})
    ], style={'margin': '20px'}),
    
    # Model Statistics
    html.Div(id='model-stats', style={'margin': '20px', 'padding': '20px',
                                      'backgroundColor': 'white', 'borderRadius': '8px',
                                      'boxShadow': '0 1px 3px rgba(0,0,0,0.1)'}),
    
    # Main Plots
    html.Div([
        dcc.Graph(id='time-series-plot', style={'height': '400px'}),
        dcc.Graph(id='coefficient-stability-plot', style={'height': '400px'}),
        dcc.Graph(id='residuals-plot', style={'height': '400px'}),
        dcc.Graph(id='autocorrelation-plot', style={'height': '400px'})
    ]),
    
    # Assumptions and Notes
    html.Div([
        html.H3("Model Assumptions & Notes", 
                style={'color': '#1f2937', 'marginBottom': '15px'}),
        html.Ul([
            html.Li("Stationarity: AR(1) assumes the time series is stationary. "
                   "If |β| ≥ 1, the process is non-stationary (unit root)."),
            html.Li("Linearity: The model assumes a linear relationship between "
                   "y_t and y_{t-1}."),
            html.Li("Residual Independence: Residuals should be uncorrelated. "
                   "Check the autocorrelation plot above."),
            html.Li("Homoscedasticity: Residual variance should be constant over time."),
            html.Li("One-Step-Ahead Predictions: These are in-sample predictions "
                   "used for model diagnostics, not true out-of-sample forecasts.")
        ], style={'color': '#4b5563', 'lineHeight': '1.8'})
    ], style={'margin': '20px', 'padding': '20px', 'backgroundColor': '#f3f4f6',
              'borderRadius': '8px', 'borderLeft': '4px solid #3b82f6'})
], style={'fontFamily': 'system-ui, -apple-system, sans-serif', 
          'backgroundColor': '#f9fafb', 'minHeight': '100vh'})

# ============================================================================
# CALLBACKS
# ============================================================================

@app.callback(
    [Output('time-series-plot', 'figure'),
     Output('coefficient-stability-plot', 'figure'),
     Output('residuals-plot', 'figure'),
     Output('autocorrelation-plot', 'figure'),
     Output('model-stats', 'children')],
    [Input('window-slider', 'value'),
     Input('scenario-slider', 'value')]
)
def update_plots(window_size, scenario_change):
    """Update all plots based on user inputs."""
    
    # Fit AR(1) model with rolling window
    model_result = fit_ar1_model(data_values, window_size=window_size)
    
    # Get dates for predictions (one period ahead)
    pred_dates = data_dates[1:len(model_result['predictions'])+1]
    pred_values = model_result['predictions']
    
    # Scenario analysis: adjust last value
    last_value = data_values[-1]
    adjusted_last = last_value * (1 + scenario_change / 100)
    scenario_pred = model_result['alpha'] + model_result['beta'] * adjusted_last
    
    # ========================================================================
    # Plot 1: Time Series with Predictions
    # ========================================================================
    fig1 = go.Figure()
    
    # Original time series
    fig1.add_trace(go.Scatter(
        x=data_dates,
        y=data_values,
        mode='lines',
        name='Original Series',
        line=dict(color='#3b82f6', width=2),
        opacity=0.8
    ))
    
    # One-step-ahead predictions
    fig1.add_trace(go.Scatter(
        x=pred_dates,
        y=pred_values,
        mode='lines',
        name='AR(1) Predictions',
        line=dict(color='#ef4444', width=2, dash='dash'),
        opacity=0.7
    ))
    
    # Scenario prediction point
    fig1.add_trace(go.Scatter(
        x=[data_dates[-1] + pd.Timedelta(days=30)],
        y=[scenario_pred],
        mode='markers',
        name=f'Scenario: {scenario_change:+.1f}%',
        marker=dict(color='#10b981', size=12, symbol='diamond'),
        hovertemplate='<b>Scenario Prediction</b><br>' +
                      f'Last Value: {adjusted_last:.2f}<br>' +
                      f'Predicted: {scenario_pred:.2f}<extra></extra>'
    ))
    
    fig1.update_layout(
        title={
            'text': 'Time Series and AR(1) One-Step-Ahead Predictions',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 18, 'color': '#1f2937'}
        },
        xaxis_title='Date',
        yaxis_title='Value',
        hovermode='x unified',
        template='plotly_white',
        height=400,
        margin=dict(l=60, r=20, t=60, b=40),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
    )
    
    # ========================================================================
    # Plot 2: Coefficient Stability
    # ========================================================================
    rolling_results = rolling_ar1_coefficients(data_values, window_size=window_size)
    
    fig2 = make_subplots(
        rows=2, cols=1,
        subplot_titles=('AR Coefficient (β) Over Time', 'Intercept (α) Over Time'),
        vertical_spacing=0.12
    )
    
    fig2.add_trace(
        go.Scatter(
            x=rolling_results['date'],
            y=rolling_results['beta'],
            mode='lines',
            name='β',
            line=dict(color='#8b5cf6', width=2),
            fill='tozeroy',
            fillcolor='rgba(139, 92, 246, 0.1)'
        ),
        row=1, col=1
    )
    
    # Add horizontal line at β=1 (unit root threshold)
    fig2.add_hline(y=1.0, line_dash='dash', line_color='red', 
                   annotation_text='Unit Root (β=1)', row=1, col=1)
    fig2.add_hline(y=-1.0, line_dash='dash', line_color='red', 
                   annotation_text='Unit Root (β=-1)', row=1, col=1)
    
    fig2.add_trace(
        go.Scatter(
            x=rolling_results['date'],
            y=rolling_results['alpha'],
            mode='lines',
            name='α',
            line=dict(color='#f59e0b', width=2),
            fill='tozeroy',
            fillcolor='rgba(245, 158, 11, 0.1)'
        ),
        row=2, col=1
    )
    
    fig2.update_xaxes(title_text='Date', row=2, col=1)
    fig2.update_yaxes(title_text='β Coefficient', row=1, col=1)
    fig2.update_yaxes(title_text='α (Intercept)', row=2, col=1)
    
    fig2.update_layout(
        title={
            'text': f'Rolling AR(1) Coefficient Stability (Window: {window_size})',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 18, 'color': '#1f2937'}
        },
        template='plotly_white',
        height=400,
        margin=dict(l=60, r=20, t=60, b=40),
        showlegend=False
    )
    
    # ========================================================================
    # Plot 3: Residuals
    # ========================================================================
    residuals = model_result['residuals']
    residual_dates = pred_dates[:len(residuals)]
    
    fig3 = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Residuals Over Time', 'Residual Distribution'),
        vertical_spacing=0.12
    )
    
    # Residuals time series
    fig3.add_trace(
        go.Scatter(
            x=residual_dates,
            y=residuals,
            mode='lines+markers',
            name='Residuals',
            line=dict(color='#6366f1', width=1),
            marker=dict(size=4, opacity=0.6)
        ),
        row=1, col=1
    )
    
    # Zero line
    fig3.add_hline(y=0, line_dash='dash', line_color='gray', row=1, col=1)
    
    # Residual histogram
    fig3.add_trace(
        go.Histogram(
            x=residuals,
            nbinsx=30,
            name='Distribution',
            marker_color='#6366f1',
            opacity=0.7
        ),
        row=2, col=1
    )
    
    fig3.update_xaxes(title_text='Date', row=1, col=1)
    fig3.update_xaxes(title_text='Residual Value', row=2, col=1)
    fig3.update_yaxes(title_text='Residual', row=1, col=1)
    fig3.update_yaxes(title_text='Frequency', row=2, col=1)
    
    fig3.update_layout(
        title={
            'text': 'Model Residuals Analysis',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 18, 'color': '#1f2937'}
        },
        template='plotly_white',
        height=400,
        margin=dict(l=60, r=20, t=60, b=40),
        showlegend=False
    )
    
    # ========================================================================
    # Plot 4: Autocorrelation Function
    # ========================================================================
    acf_result = calculate_autocorrelation(residuals, max_lag=15)
    
    fig4 = go.Figure()
    
    fig4.add_trace(go.Bar(
        x=acf_result['lags'],
        y=acf_result['acf'],
        name='ACF',
        marker_color='#ec4899',
        opacity=0.7
    ))
    
    # Add confidence bands (±2/sqrt(n))
    n = len(residuals)
    conf_band = 2 / np.sqrt(n)
    fig4.add_hline(y=conf_band, line_dash='dash', line_color='gray',
                   annotation_text=f'95% Confidence Band (+{conf_band:.3f})')
    fig4.add_hline(y=-conf_band, line_dash='dash', line_color='gray',
                   annotation_text=f'95% Confidence Band (-{conf_band:.3f})')
    
    fig4.update_layout(
        title={
            'text': 'Residual Autocorrelation Function (ACF)',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 18, 'color': '#1f2937'}
        },
        xaxis_title='Lag',
        yaxis_title='Autocorrelation',
        template='plotly_white',
        height=400,
        margin=dict(l=60, r=20, t=60, b=40),
        showlegend=False
    )
    
    # ========================================================================
    # Model Statistics Display
    # ========================================================================
    stats_html = html.Div([
        html.H3("Current Model Estimates", 
                style={'color': '#1f2937', 'marginBottom': '15px'}),
        html.Div([
            html.Div([
                html.P("AR Coefficient (β)", 
                       style={'margin': '0', 'color': '#6b7280', 'fontSize': '14px'}),
                html.H2(f"{model_result['beta']:.4f}", 
                        style={'margin': '5px 0', 'color': '#1f2937', 'fontSize': '28px'})
            ], style={'display': 'inline-block', 'marginRight': '40px', 'textAlign': 'center'}),
            html.Div([
                html.P("Intercept (α)", 
                       style={'margin': '0', 'color': '#6b7280', 'fontSize': '14px'}),
                html.H2(f"{model_result['alpha']:.4f}", 
                        style={'margin': '5px 0', 'color': '#1f2937', 'fontSize': '28px'})
            ], style={'display': 'inline-block', 'marginRight': '40px', 'textAlign': 'center'}),
            html.Div([
                html.P("R²", 
                       style={'margin': '0', 'color': '#6b7280', 'fontSize': '14px'}),
                html.H2(f"{model_result['r_squared']:.4f}", 
                        style={'margin': '5px 0', 'color': '#1f2937', 'fontSize': '28px'})
            ], style={'display': 'inline-block', 'marginRight': '40px', 'textAlign': 'center'}),
            html.Div([
                html.P("Scenario Prediction", 
                       style={'margin': '0', 'color': '#6b7280', 'fontSize': '14px'}),
                html.H2(f"{scenario_pred:.4f}", 
                        style={'margin': '5px 0', 'color': '#10b981', 'fontSize': '28px'})
            ], style={'display': 'inline-block', 'textAlign': 'center'})
        ], style={'display': 'flex', 'justifyContent': 'center', 'flexWrap': 'wrap'}),
        html.P([
            html.Strong("Stationarity Check: "),
            "|β| = " + f"{abs(model_result['beta']):.4f}" + 
            (" < 1 (Stationary)" if abs(model_result['beta']) < 1 
             else " ≥ 1 (Non-stationary - Unit Root)")
        ], style={'marginTop': '20px', 'color': '#374151', 'fontSize': '14px',
                  'padding': '10px', 'backgroundColor': '#f3f4f6', 'borderRadius': '4px'})
    ])
    
    return fig1, fig2, fig3, fig4, stats_html

# ============================================================================
# RUN APP
# ============================================================================

if __name__ == '__main__':
    app.run(debug=True, port=8050)

