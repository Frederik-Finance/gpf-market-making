import logging
import os
import pandas as pd
import atexit
import requests
import threading
import time
import dash
import logging, os, pandas as pd, atexit, threading, time, socket
# >>> ASYNC PATCH: ADD/CHANGE IMPORTS >>>
import asyncio, platform
# Use uvloop for better performance on Linux/macOS
if platform.system() != "Windows":
    import uvloop
    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
# <<< ASYNC PATCH <<<
from dash import dcc, html, dash_table
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np # Needed for np.exp, np.sqrt
from datetime import datetime, timezone # Import datetime and timezone
from dash import callback_context
# Import refactored modules
import config
from exchange.binance_async import AsyncOrderbookCollector
from exchange.binance import BinanceOrderbookCollector, _collector_worker
from market_making.strategy import MarketMakingStrategy
from market_making.execution import OrderExecution
from market_making.inventory import InventoryManager
from market_making.strategy import calculate_optimal_bid_ask_quantities_utility
from market_making.risk_manager import RiskManager
import socket
from queue import Queue, Empty

def tcp_ping(host="testnet.binancefuture.com", port=443, timeout=1.0):
    try:
        t0 = time.perf_counter()
        sock = socket.create_connection((host, port), timeout=timeout)
        sock.close()
        return time.perf_counter() - t0
    except OSError:
        return float("inf")

# --- Dash App ---

# Global instances (will be initialized in __main__)
strategy_instance = None
collector_instance = None
inventory_manager_instance = None
order_execution_instance = None
risk_manager_instance     = None

def flush_log_data_to_file():
    global strategy_instance # To access the global instance
    # config is imported at module level, so it's accessible directly via config.SOMETHING

    if not strategy_instance or not hasattr(strategy_instance, 'pf_filter') or not strategy_instance.pf_filter:
        print(f"[{datetime.now(timezone.utc)}] Log flushing: Strategy or PF not fully initialized.")
        return

    # Ensure pf_filter has log_data_history
    if not hasattr(strategy_instance.pf_filter, 'log_data_history'):
        print(f"[{datetime.now(timezone.utc)}] Log flushing: log_data_history not found in pf_filter.")
        return

    log_dir = config.LOGGING_DIRECTORY
    symbol = strategy_instance.symbol
    pf_filter = strategy_instance.pf_filter

    data_to_write = []
    try:
        while True:
            data_to_write.append(pf_filter.log_data_history.popleft())
    except IndexError: # Deque is empty
        pass
    except AttributeError as e:
        print(f"[{datetime.now(timezone.utc)}] Log flushing: Error accessing log_data_history deque: {e}")
        return

    if not data_to_write:
        return

    try:
        os.makedirs(log_dir, exist_ok=True)
        # Using timezone.utc for consistent timestamp naming
        ts_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f") 
        filename = os.path.join(log_dir, f"{ts_str}_{symbol}_marketdata.csv")
        
        df = pd.DataFrame(data_to_write) 
        df.to_csv(filename, index=False, header=True)
        print(f"[{datetime.now(timezone.utc)}] Flushed {len(data_to_write)} log entries to {filename}")

    except Exception as e:
        print(f"[{datetime.now(timezone.utc)}] Error flushing log data for {symbol}: {e}")

app = dash.Dash(__name__, external_stylesheets=['https://codepen.com/chriddyp/pen/bWLwgP.css'])
app.title = "Real-time Price & Volatility Estimation (Utility Optimal Spread)"

app.layout = html.Div([
    dcc.Store(id='config-store', storage_type='memory'),
    # store risk params:
        dcc.Store(id='risk-config-store',
        data={
            'notional':     config.RISK_MAX_NET_NOTIONAL,
            'qty':          config.RISK_MAX_POSITION_QTY,
            'maint_margin': config.RISK_MAX_MAINT_MARGIN,
            'dd':           config.RISK_MAX_INTRADAY_DD,
        },
          storage_type='memory'),
    # -------------------------------------------------------
    
    html.H2(id='page-title', children=f'Price & Volatility Estimation (Utility Optimal Spread)'),
    dcc.Tabs(id="app-tabs", value='tab-overview', children=[
        dcc.Tab(label='Overview', value='tab-overview', children=[
            # PARAMETER CONTROLS + SINGLE APPLY BUTTON
            html.Div([
                # α control
                html.Div([
                    html.Label("Risk Aversion (α):", style={'marginRight':'8px'}),
                    dcc.Input(
                        id='alpha-input',
                        type='number',
                        value=config.ALPHA_RISK_AVERSION,
                        step=0.001,
                        style={'width':'100px'}
                    )
                ], style={'display':'flex','alignItems':'center','marginRight':'20px'}),

                # skew control
                html.Div([
                    html.Label("Inventory Skew Sensitivity:", style={'marginRight':'8px'}),
                    dcc.Input(
                        id='skew-input',
                        type='number',
                        value=config.INVENTORY_SKEW_SENSITIVITY,
                        step=0.0001,
                        style={'width':'100px'}
                    )
                ], style={'display':'flex','alignItems':'center','marginRight':'20px'}),

                # Single Apply button
                html.Button('Apply', id='apply-button', n_clicks=0)
            ], style={
                'display': 'flex',
                'justifyContent': 'flex-end',
                'alignItems': 'center',
                'padding': '10px',
                'borderBottom': '1px solid #ccc'
            }),

            dcc.Graph(id='price-graph', style={'height': '40vh'}),

            dcc.Graph(id='volatility-graph', style={'height': '30vh'}),
            dcc.Graph(id='volume-lambda-graph', style={'height': '30vh'}),

            html.H4('Orderbook Levels and Quotes'),
            dash_table.DataTable(
                id='orderbook-table',
                columns=[
                    {'name': 'Bid Qty', 'id': 'bid_qty', 'type':'numeric', 'format':{'specifier':'.5f'}},
                    {'name': 'Opt. Bid',  'id': 'ob_px',  'type':'numeric', 'format':{'specifier':'.5f'}},
                    {'name': 'Bid Px',  'id': 'bid_px',  'type':'numeric', 'format':{'specifier':'.5f'}},
                    {'name': 'Mkt_Mid',    'id': 'm_mid',    'type':'numeric', 'format':{'specifier':'.5f'}},
                    {'name': 'Ask Px',  'id': 'ask_px',  'type':'numeric', 'format':{'specifier':'.5f'}},
                    {'name': 'Opt. Ask',  'id': 'oa_px',  'type':'numeric', 'format':{'specifier':'.5f'}},
                    {'name': 'Ask Qty', 'id': 'ask_qty', 'type':'numeric', 'format':{'specifier':'.5f'}},
                ],
                style_cell={'textAlign': 'center', 'minWidth': '100px','width':'100px','maxWidth':'100px'},
                fixed_columns={'headers': True, 'data': 0}
            ),

            html.H4('Strategy & Particle Filter Parameters'),
            dash_table.DataTable(
                id='pf-params-table',
                columns=[
                    {'name': 'Parameter', 'id': 'param'},
                    {'name': 'Value', 'id': 'value', 'type':'text'}
                ],
                style_cell={'textAlign': 'left'},
                style_data_conditional=[
                    {'if': {'column_id': 'param'}, 'fontWeight': 'bold'}
                ]
            ),

            html.H4('Current Optimal Spread & Quantities'),
            dash_table.DataTable(
                id='strategy-metrics-table',
                columns=[
                    {'name': 'Metric', 'id': 'metric'},
                    {'name': 'Value', 'id': 'value', 'type':'text'}
                ],
                style_cell={'textAlign': 'left'},
                style_data_conditional=[
                    {'if': {'column_id': 'metric'}, 'fontWeight': 'bold'}
                ]
            ),

            html.H4('Inventory & Open Orders'),
            html.Div(id='current-inventory-text', style={'padding': '10px', 'fontSize': '14px'}),
            html.Div(id='open-orders-text', style={'padding': '10px', 'fontSize': '14px'}),
        ]),
        dcc.Tab(label='Performance & Risk', value='tab-performance-risk', children=[
            html.Div([html.H4('ESS & Resampling'), dcc.Graph(id='ess-resampling-graph', style={'height': '30vh'})]),
            html.Div([html.H4('Inventory & Skew'), dcc.Graph(id='inventory-skew-graph', style={'height': '30vh'})]),
            html.Div([html.H4('Spread Analysis'), dcc.Graph(id='spread-analysis-graph', style={'height': '30vh'})]),
            html.Div([html.H4('Max Expected Utility'), dcc.Graph(id='expected-utility-graph', style={'height': '30vh'})]),
        ]),
        dcc.Tab(label='Model Diagnostics', value='tab-model-diagnostics', children=[
            html.Div([html.H4('Particle Filter Innovation'), dcc.Graph(id='innovation-graph', style={'height': '30vh'})]),
            html.Div([html.H4('GMM Likelihoods'), dcc.Graph(id='gmm-likelihoods-graph', style={'height': '30vh'})]),
        ]),
        dcc.Tab(label='Risk Limits', value='tab-risk-limits', children=[
            # ── FLEX WRAPPER: left = risk limits, right = account info ────────────
            html.Div(style={'display': 'flex',
                            'justifyContent': 'space-between',
                            'alignItems': 'flex-start',
                            'gap': '32px',
                            'padding': '10px'}, children=[

                # LEFT PANE ───────────────────────────────────────────────────────
                html.Div(style={'flex': '0 0 40%'}, children=[
                    html.H4('Current Risk Thresholds'),
                    dash_table.DataTable(
                        id='risk-params-table',
                        columns=[
                            {'name':'Parameter','id':'param'},
                            {'name':'Limit','id':'limit','type':'numeric','format':{'specifier':',.0f'}},
                            {'name':'Current Exposure','id':'current','type':'numeric','format':{'specifier':',.0f'}},
                            {'name':'Alert','id':'alert'},
                        ],
                        style_cell={
                            'textAlign': 'left',
                            'padding':  '4px',
                            'minWidth': '30px', 'width': '50px', 'maxWidth': '50px',
                        },
                        style_data_conditional=[
                            # ––– bold first column –––
                            {'if': {'column_id': 'param'}, 'fontWeight': 'bold'},

                            # ––– amber if 80-99 % of limit –––
                            {'if': {'filter_query': '{alert} = "WARNING!"'},
                            'backgroundColor': '#fff2cc'},

                            # ––– red if ≥ 100 % –––
                            {'if': {'filter_query': '{alert} = "BREACHED!"'},
                            'backgroundColor': '#ffcccc'},
                        ],
                        style_header={'fontWeight': 'bold'},
                    ),
                    html.Hr(),
                    # user input boxes + Apply button (unchanged)
                    html.Div([
                        html.Div([
                            html.Label("Max Net Notional (USDT):",
                                    style={'marginRight': '6px'}),
                            dcc.Input(id='risk-notional-input', type='number',
                                    step=100.0,
                                    value=config.RISK_MAX_NET_NOTIONAL,
                                    style={'width': '120px'}),
                        ], style={'display': 'flex', 'alignItems': 'center',
                                'marginRight': '18px'}),
                        html.Div([
                            html.Label("Max Position Qty:",
                                    style={'marginRight': '6px'}),
                            dcc.Input(id='risk-qty-input', type='number',
                                    step=1.0,
                                    value=config.RISK_MAX_POSITION_QTY,
                                    style={'width': '120px'}),
                        ], style={'display': 'flex', 'alignItems': 'center',
                                'marginRight': '18px'}),
                        html.Div([
                            html.Label("Max Daily Loss (USDT):",
                                    style={'marginRight': '6px'}),
                            dcc.Input(id='risk-daily-loss-input', type='number',
                                    step=10.0,
                                    value=config.RISK_MAX_DAILY_LOSS,
                                    style={'width': '120px'}),
                        ], style={'display': 'flex', 'alignItems': 'center',
                                'marginRight': '18px'}),
                        html.Div([
                            html.Label("Max Draw-down (USDT):",
                                    style={'marginRight': '6px'}),
                            dcc.Input(id='risk-dd-input', type='number',
                                    step=10.0,
                                    value=config.RISK_MAX_INTRADAY_DD,
                                    style={'width': '120px'}),
                        ], style={'display': 'flex', 'alignItems': 'center'}),
                        html.Button('Apply Risk Limits',
                                    id='risk-apply-button',
                                    n_clicks=0,
                                    style={'marginLeft': '24px'}),
                    ], style={'display': 'flex',
                            'flexWrap': 'wrap',
                            'alignItems': 'center',
                            'paddingTop': '10px'}),
                ]),
                # MIDDLE PANE ──────────────────────────────────────────────────
                html.Div(style={'flex': '0 0 15%'}, children=[
                    html.H4('Latency Watchdog (ms)'),
                    dash_table.DataTable(
                        id='latency-table',
                        columns=[{'name': 'Metric', 'id': 'metric'},
                                {'name': 'Value',  'id': 'value'}],
                        style_cell={'textAlign': 'left',
                                    'padding': '4px',
                                    'minWidth': '30px', 'width': '50px', 'maxWidth': '50px'},
                        style_data_conditional=[
                            # red ≥ limit
                            {'if': {'filter_query': '{alert} = "breach"'},
                            'backgroundColor': '#ffcccc'},
                            # amber 80–99 %
                            {'if': {'filter_query': '{alert} = "warn"'},
                            'backgroundColor': '#fff2cc'},
                        ],
                        style_header={'fontWeight': 'bold'},
                    ),
                    # +++ ADDED: New Manual Controls section +++
                    html.Hr(),
                    html.H4('Manual Controls'),
                    html.Div([
                        html.Button('Block All Quotes', id='manual-block-all-button', n_clicks=0, style={'width': '100%', 'marginBottom': '5px'}),
                        html.Button('Block Bids', id='manual-block-bid-button', n_clicks=0, style={'width': '100%', 'marginBottom': '5px'}),
                        html.Button('Block Asks', id='manual-block-ask-button', n_clicks=0, style={'width': '100%'}),
                    ], style={'marginTop': '20px'})
                ]),
                # RIGHT PANE ──────────────────────────────────────────────────────
                html.Div(style={'flex': '0 0 30%'}, children=[
                    html.H4('Current Account Info'),
                    dash_table.DataTable(
                        id='account-info-table',
                        columns=[{'name': 'Metric', 'id': 'metric'},
                                {'name': 'Value',  'id': 'value'}],
                        style_cell={'textAlign': 'left',
                                    'padding': '4px',
                                    'minWidth': '10px', 'width': '20px', 'maxWidth': '20px'},
                        style_data_conditional=[{'if': {'column_id': 'metric'},
                                                'fontWeight': 'bold'}],
                    ),
                ]),
            ]),
        ]),
    ]),

    dcc.Interval(id='interval-component', interval=1000, n_intervals=0),
    html.Div(id='status-text', style={'padding': '10px', 'fontSize': '14px'})
])

@app.callback(
    Output('config-store', 'data'),
    Input('apply-button', 'n_clicks'),
    State('alpha-input',    'value'),
    State('skew-input',     'value'),
)
def save_params(n_clicks, alpha_value, skew_value):
    if n_clicks:
        return {'alpha': alpha_value, 'skew': skew_value}
    return dash.no_update

@app.callback(
    [
     Output('price-graph', 'figure'),
     Output('volatility-graph', 'figure'),
     Output('volume-lambda-graph', 'figure'),
     Output('status-text', 'children'),
     Output('page-title', 'children'),
     Output('orderbook-table', 'data'),
     Output('pf-params-table', 'data'),
     Output('strategy-metrics-table', 'data'),
     Output('current-inventory-text', 'children'),
     Output('open-orders-text', 'children'),
     # New outputs for additional graphs
     Output('ess-resampling-graph', 'figure'),
     Output('inventory-skew-graph', 'figure'),
     Output('spread-analysis-graph', 'figure'),
     Output('expected-utility-graph', 'figure'),
     Output('innovation-graph', 'figure'),
     Output('gmm-likelihoods-graph', 'figure'),
    ],
    Input('interval-component', 'n_intervals'),
    Input('config-store',        'data')
)

# def update_all_graphs(n):
def update_all_graphs(n, config_data):
    # --- A) pull in user params or fallback to defaults ---
    alpha = (config_data.get('alpha')
             if config_data and config_data.get('alpha') is not None
             else config.ALPHA_RISK_AVERSION)
    skew  = (config_data.get('skew')
             if config_data and config_data.get('skew') is not None
             else config.INVENTORY_SKEW_SENSITIVITY)

    # --- B) write them into config & strategy ---
    config.ALPHA_RISK_AVERSION                   = float(alpha)
    strategy_instance.config.ALPHA_RISK_AVERSION = float(alpha)
    config.INVENTORY_SKEW_SENSITIVITY                   = float(skew)
    strategy_instance.config.INVENTORY_SKEW_SENSITIVITY = float(skew)

    # --- C) force a one-off recalc of optimal bid/ask exactly as before ---
    pf        = strategy_instance.pf_filter
    particles = pf.particles
    weights   = pf.weights
    lam_hist  = pf.lambda_t_history

    xt = particles[:,0] if particles.size else np.array([])
    zt = particles[:,1] if particles.size else np.array([])
    mean_xt    = np.average(xt, weights=weights) if xt.size and weights.size else None
    current_lam = lam_hist[-1] if lam_hist else None

    inv        = inventory_manager_instance.get_position()
    delta_skew = - inv * strategy_instance.config.INVENTORY_SKEW_SENSITIVITY

    best_b, best_a, best_qb, best_qa, _ = calculate_optimal_bid_ask_quantities_utility(
        mean_xt,
        xt,
        zt,
        weights,
        current_lam,
        strategy_instance.config.ALPHA_RISK_AVERSION,
        strategy_instance.config.CANDIDATE_QUANTITIES,
        strategy_instance.config.OPTIMAL_SPREAD_MAX_BPS,
        strategy_instance.config.OPTIMAL_SPREAD_N_STEPS,
        strategy_instance.config.TICK_SIZE_FOR_SPREAD_SEARCH,
        strategy_instance.config.MIN_SPREAD_ABS_TICKS,
        delta_skew
    )
    strategy_instance.optimal_bid = best_b
    strategy_instance.optimal_ask = best_a
    strategy_instance.optimal_qb  = best_qb
    strategy_instance.optimal_qa  = best_qa

    # Initialize figures for new graphs
    fig_ess_resampling = go.Figure()
    fig_inventory_skew = go.Figure()
    fig_spread_analysis = go.Figure()
    fig_expected_utility = go.Figure()
    fig_innovation = go.Figure()
    fig_gmm_likelihoods = go.Figure()

    empty_figure_layout = dict(template="plotly_white", xaxis=dict(showticklabels=False), yaxis=dict(showticklabels=False))

    # Access data from the global strategy instance
    if strategy_instance is None or collector_instance is None or order_execution_instance is None or inventory_manager_instance is None or not hasattr(strategy_instance, 'pf_filter'):
        # Return empty data for all outputs during initialization
        fig_ess_resampling.update_layout(title='Waiting for ESS Data...', **empty_figure_layout)
        fig_inventory_skew.update_layout(title='Waiting for Inventory Data...', **empty_figure_layout)
        fig_spread_analysis.update_layout(title='Waiting for Spread Data...', **empty_figure_layout)
        fig_expected_utility.update_layout(title='Waiting for Utility Data...', **empty_figure_layout)
        fig_innovation.update_layout(title='Waiting for Innovation Data...', **empty_figure_layout)
        fig_gmm_likelihoods.update_layout(title='Waiting for GMM Data...', **empty_figure_layout)
        return {}, {}, {}, "Initializing...", "Price & Volatility Estimation (Utility Optimal Spread)", [], [], [], "Initializing Inventory...", "Initializing Open Orders...", fig_ess_resampling, fig_inventory_skew, fig_spread_analysis, fig_expected_utility, fig_innovation, fig_gmm_likelihoods

    timestamps = list(strategy_instance.pf_filter.timestamps_history)
    observed_prices = list(strategy_instance.pf_filter.observed_prices_history) # Used for main price chart

    # Make copies of particle data for thread safety if PF updates concurrently
    current_particles_xt = np.copy(strategy_instance.pf_filter.particles[:, 0]) if strategy_instance.pf_filter.particles.ndim > 1 and strategy_instance.pf_filter.particles.shape[1] > 0 else np.array([])
    current_particles_zt = np.copy(strategy_instance.pf_filter.particles[:, 1]) if strategy_instance.pf_filter.particles.ndim > 1 and strategy_instance.pf_filter.particles.shape[1] > 1 else np.array([])
    current_particle_weights = np.copy(strategy_instance.pf_filter.weights)

    estimated_xt_log_hist = list(strategy_instance.pf_filter.estimated_xt_history)
    estimated_prices_hist = [np.exp(xt) if xt is not None else None for xt in estimated_xt_log_hist] # For main price chart

    estimated_zt_log_hist = list(strategy_instance.pf_filter.estimated_zt_history)
    estimated_daily_vols_hist = [np.exp(dv) if dv is not None else None for dv in estimated_zt_log_hist] # For main vol chart

    lambda_t_values = list(strategy_instance.pf_filter.lambda_t_history) # For main vol/lambda chart
    volume_values = list(strategy_instance.pf_filter.volume_history) # For main vol/lambda chart

    current_symbol_upper = strategy_instance.symbol.upper()
    yaxis_price_title = f'Price ({current_symbol_upper.replace("USDT", "")}/USDT)' # For main price chart
    page_title_text = f'Price & Vol Estimation for {current_symbol_upper} (Utility Optimal Spread)' # For page title

    # Calculate current estimated true log price (mean of particles)
    current_est_log_price_xt_mean = None
    if current_particles_xt.size > 0 and current_particle_weights.size > 0 :
         current_est_log_price_xt_mean = np.average(current_particles_xt, weights=current_particle_weights)

    # Get optimal spread from the strategy instance for main price chart and status
    optimal_b_utility = getattr(strategy_instance, 'optimal_bid', None)
    optimal_a_utility = getattr(strategy_instance, 'optimal_ask', None)
    max_util_current = getattr(strategy_instance, 'max_utility', -np.inf) # Current max utility for status

    # --- Standard Plots (Overview Tab) ---
    fig_price = go.Figure()
    if timestamps and any(p is not None for p in estimated_prices_hist):
        fig_price.add_trace(go.Scatter(x=timestamps, y=observed_prices, mode='lines+markers', name='Observed Mid-Price', marker=dict(size=3,opacity=0.7), line=dict(width=1)))
        fig_price.add_trace(go.Scatter(x=timestamps, y=estimated_prices_hist, mode='lines', name='Est. True Price (e^Xt)', line=dict(color='red', width=2)))
        if optimal_b_utility is not None and optimal_a_utility is not None and timestamps:
            optimal_b_plot = [optimal_b_utility] * len(timestamps)
            optimal_a_plot = [optimal_a_utility] * len(timestamps)
            fig_price.add_trace(go.Scatter(x=timestamps, y=optimal_b_plot, mode='lines', name=f'Utility Opt. Bid (α={strategy_instance.config.ALPHA_RISK_AVERSION})', line=dict(color='darkgreen', dash='longdash', width=1.5)))
            fig_price.add_trace(go.Scatter(x=timestamps, y=optimal_a_plot, mode='lines', name=f'Utility Opt. Ask (α={strategy_instance.config.ALPHA_RISK_AVERSION})', line=dict(color='indigo', dash='longdash', width=1.5)))
        fig_price.update_layout(title='Price Estimation and Optimal Spreads', xaxis_title='Time (UTC)', yaxis_title=yaxis_price_title, template="plotly_white", legend=dict(yanchor="top",y=0.99,xanchor="left",x=0.01), margin=dict(t=40,b=40,l=50,r=30))
    else:
        fig_price.update_layout(title=f'Waiting for Price Data for {current_symbol_upper}...', **empty_figure_layout)

    fig_vol = go.Figure()
    current_ann_vol_val_for_status = "N/A" # For status message
    if timestamps and any(v is not None for v in estimated_daily_vols_hist):
        ann_vol_hist = [dv * np.sqrt(365) * 100 if dv is not None else None for dv in estimated_daily_vols_hist]
        if ann_vol_hist and ann_vol_hist[-1] is not None:
            current_ann_vol_val_for_status = f"{ann_vol_hist[-1]:.2f}%"
        fig_vol.add_trace(go.Scatter(x=timestamps, y=ann_vol_hist, mode='lines', name='Est. Annualized Volatility'))
        fig_vol.update_layout(title='Asset Volatility Estimation', xaxis_title='Time (UTC)', yaxis_title='Annualized Volatility (%)', template="plotly_white", margin=dict(t=40,b=40,l=50,r=30))
    else:
        fig_vol.update_layout(title='Waiting for Volatility Data...', **empty_figure_layout)

    fig_vol_lambda = make_subplots(specs=[[{"secondary_y": True}]])
    if timestamps and any(v is not None for v in volume_values): # Check volume_values instead of estimated_daily_vols_hist
        fig_vol_lambda.add_trace(go.Scatter(x=timestamps, y=volume_values, name='Book Volume'), secondary_y=False)
        fig_vol_lambda.add_trace(go.Scatter(x=timestamps, y=lambda_t_values, name='Λt Factor'), secondary_y=True)
        fig_vol_lambda.update_layout(title='Market Volume and Λt (Obs. Noise Factor)', xaxis_title='Time (UTC)', template="plotly_white",legend=dict(yanchor="top",y=0.99,xanchor="left",x=0.01), margin=dict(t=40,b=40,l=50,r=30))
        fig_vol_lambda.update_yaxes(title_text="Total Best Bid/Ask Qty", secondary_y=False, type="log" if any(v is not None and v > 0 for v in volume_values) else "linear")
        fig_vol_lambda.update_yaxes(title_text="Λt Value (Log Scale)", secondary_y=True, type="log" if any(lv is not None and lv > 0 for lv in lambda_t_values) else "linear")
    else:
        fig_vol_lambda.update_layout(title='Waiting for Volume/Λt Data...', **empty_figure_layout)

    mu_target_val_for_status = f"{strategy_instance.pf_filter.current_mu_price_target:.4f}" if strategy_instance.pf_filter.current_mu_price_target is not None else "N/A"
    optimal_spread_info_for_status = f"Opt Spread: [{optimal_b_utility:.2f} - {optimal_a_utility:.2f}] (Util: {max_util_current:.3g})" if optimal_b_utility is not None else "Opt Spread: N/A"

    status_msg = (f"Ts: {datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC. Pts: {len(timestamps)}. "
                  f"μ_target_X(log): {mu_target_val_for_status}. Last Ann.Vol: {current_ann_vol_val_for_status}. {optimal_spread_info_for_status} "
                  f"θ_vol(log): {strategy_instance.config.OU_THETA_VOL:.3f}.")

    # --- Data for Tables (Overview Tab) ---
    orderbook_rows = []
    if collector_instance:
        for lvl in range(5):
            b_px, b_qty = (None, None)
            a_px, a_qty = (None, None)
            if lvl < len(collector_instance.current_bids):
                b_px, b_qty = collector_instance.current_bids[lvl]
            if lvl < len(collector_instance.current_asks):
                a_px, a_qty = collector_instance.current_asks[lvl]
            m_mid = (b_px + a_px) / 2 if (b_px is not None and a_px is not None) else None
            orderbook_rows.append({
                'bid_qty': round(b_qty,5) if b_qty is not None else None, 'ob_px' : round(optimal_b_utility,5) if optimal_b_utility is not None else None,
                'bid_px' : round(b_px,5) if b_px is not None else None, 'm_mid'   : round(m_mid,5) if m_mid is not None else None,
                'ask_px' : round(a_px,5) if a_px is not None else None, 'oa_px' : round(optimal_a_utility,5) if optimal_a_utility is not None else None,
                'ask_qty': round(a_qty,5) if a_qty is not None else None
            })

    pf_params_data = [
        {'param': 'N_PARTICLES', 'value': strategy_instance.config.N_PARTICLES},
        {'param': 'OU_KAPPA_PRICE', 'value': f"{strategy_instance.config.OU_KAPPA_PRICE:.3f}"},
        {'param': 'OU_KAPPA_VOL', 'value': f"{strategy_instance.config.OU_KAPPA_VOL:.3f}"},
        {'param': 'OU_THETA_VOL', 'value': f"{strategy_instance.config.OU_THETA_VOL:.3f}"},
        {'param': 'OU_SIGMA_VOL', 'value': f"{strategy_instance.config.OU_SIGMA_VOL:.3f}"},
        {'param': 'OU_RHO_CORR', 'value': f"{strategy_instance.config.OU_RHO_CORR:.2f}"},
        {'param': 'Current μ_price_target (log)', 'value': mu_target_val_for_status}, # Use status var
        {'param': 'Last Ann. Volatility', 'value': current_ann_vol_val_for_status}, # Use status var
        {'param': 'LAMBDA_BASE', 'value': f"{strategy_instance.config.LAMBDA_BASE:.4f}"},
        {'param': 'LAMBDA_VOLUME_SENSITIVITY', 'value': f"{strategy_instance.config.LAMBDA_VOLUME_SENSITIVITY:.1f}"},
    ]

    optimal_qb = getattr(strategy_instance, 'optimal_qb_float', None)
    optimal_qa = getattr(strategy_instance, 'optimal_qa_float', None)
    strategy_metrics_data = [
        {'metric': 'Optimal Bid Price', 'value': f"{optimal_b_utility:.5f}" if optimal_b_utility is not None else "N/A"},
        {'metric': 'Optimal Ask Price', 'value': f"{optimal_a_utility:.5f}" if optimal_a_utility is not None else "N/A"},
        {'metric': 'Optimal Bid Quantity', 'value': f"{optimal_qb:.5f}" if optimal_qb is not None else "N/A"},
        {'metric': 'Optimal Ask Quantity', 'value': f"{optimal_qa:.5f}" if optimal_qa is not None else "N/A"},
        {'metric': 'Max Expected Utility', 'value': f"{max_util_current:.3g}" if max_util_current != -np.inf else "N/A"}, # Use current
        {'metric': 'ALPHA_RISK_AVERSION', 'value': f"{strategy_instance.config.ALPHA_RISK_AVERSION:.3f}"},
        {'metric': 'OPTIMAL_SPREAD_MAX_BPS', 'value': strategy_instance.config.OPTIMAL_SPREAD_MAX_BPS},
        {'metric': 'OPTIMAL_SPREAD_N_STEPS', 'value': strategy_instance.config.OPTIMAL_SPREAD_N_STEPS},
        {'metric': 'TICK_SIZE_FOR_SPREAD_SEARCH', 'value': f"{strategy_instance.config.TICK_SIZE_FOR_SPREAD_SEARCH:.5f}"},
        {'metric': 'MIN_SPREAD_ABS_TICKS', 'value': strategy_instance.config.MIN_SPREAD_ABS_TICKS},
        {'metric': 'QUANTITY_MIN', 'value': f"{strategy_instance.config.QUANTITY_MIN:.5f}"},
        {'metric': 'QUANTITY_MAX', 'value': f"{strategy_instance.config.QUANTITY_MAX:.5f}"},
        {'metric': 'QUANTITY_STEPS', 'value': strategy_instance.config.QUANTITY_STEPS},
    ]

    current_position = inventory_manager_instance.get_position()
    inventory_text = f"Current Position: {current_position:.5f} {current_symbol_upper.replace('USDT', '')}. (Note: Balance info not real-time in dashboard)"
    open_orders_count = order_execution_instance._get_current_open_order_count()
    max_open_orders_limit = order_execution_instance.max_open_orders
    open_orders_text = f"Open Orders: {open_orders_count} / {max_open_orders_limit} (Tracked by Strategy)"

    # --- Data for New Plots (Performance & Risk, Model Diagnostics Tabs) ---
    log_data_list = []
    if strategy_instance and hasattr(strategy_instance, 'pf_filter') and hasattr(strategy_instance.pf_filter, 'log_data_history'):
        log_data_list = list(strategy_instance.pf_filter.log_data_history)

    if not log_data_list:
        fig_ess_resampling.update_layout(title='ESS & Resampling: No Data', **empty_figure_layout)
        fig_inventory_skew.update_layout(title='Inventory & Skew: No Data', **empty_figure_layout)
        fig_spread_analysis.update_layout(title='Spread Analysis: No Data', **empty_figure_layout)
        fig_expected_utility.update_layout(title='Max Expected Utility: No Data', **empty_figure_layout)
        fig_innovation.update_layout(title='PF Innovation: No Data', **empty_figure_layout)
        fig_gmm_likelihoods.update_layout(title='GMM Likelihoods: No Data', **empty_figure_layout)
    else:
        log_timestamps_hist = [pd.to_datetime(d.get('timestamp')) for d in log_data_list if d.get('timestamp')] # Ensure datetime for x-axis

        # ESS & Resampling Graph
        ess_hist = [d.get('ESS') for d in log_data_list]
        resampled_hist = [d.get('resampled_this_step') for d in log_data_list]
        fig_ess_resampling = make_subplots(specs=[[{"secondary_y": True}]])
        fig_ess_resampling.add_trace(go.Scatter(x=log_timestamps_hist, y=ess_hist, mode='lines', name='ESS'), secondary_y=False)
        # Plot resampling events as markers on a trace (easier than shapes for dynamic data)
        resample_points_x = [ts for ts, resampled in zip(log_timestamps_hist, resampled_hist) if resampled]
        resample_points_y = [ess_hist[i] for i, resampled in enumerate(resampled_hist) if resampled] # Plot on ESS value
        if resample_points_x:
             fig_ess_resampling.add_trace(go.Scatter(x=resample_points_x, y=resample_points_y, mode='markers', name='Resampled', marker=dict(color='red', size=8, symbol='circle-open')), secondary_y=False)
        fig_ess_resampling.update_layout(title='Effective Sample Size (ESS) & Resampling', xaxis_title='Time (UTC)', template="plotly_white", margin=dict(t=40,b=40,l=50,r=30))
        fig_ess_resampling.update_yaxes(title_text="ESS", secondary_y=False)
        fig_ess_resampling.update_yaxes(showticklabels=False, secondary_y=True) # Hide secondary y-axis ticks if only markers

        # Inventory & Skew Graph
        inventory_hist = [d.get('current_inventory_position') for d in log_data_list]
        skew_hist = [d.get('delta_skew') for d in log_data_list]
        fig_inventory_skew = make_subplots(specs=[[{"secondary_y": True}]])
        fig_inventory_skew.add_trace(go.Scatter(x=log_timestamps_hist, y=inventory_hist, mode='lines', name='Inventory'), secondary_y=False)
        fig_inventory_skew.add_trace(go.Scatter(x=log_timestamps_hist, y=skew_hist, mode='lines', name='Skew (δ)'), secondary_y=True)
        fig_inventory_skew.update_layout(title='Inventory Position & Quoting Skew', xaxis_title='Time (UTC)', template="plotly_white", margin=dict(t=40,b=40,l=50,r=30))
        fig_inventory_skew.update_yaxes(title_text="Inventory", secondary_y=False)
        fig_inventory_skew.update_yaxes(title_text="Skew (δ)", secondary_y=True)

        # Spread Analysis Graph
        opt_bid_hist = [d.get('optimal_bid_price') for d in log_data_list]
        opt_ask_hist = [d.get('optimal_ask_price') for d in log_data_list]
        l1_bid_hist = [d.get('bid_price_l1') for d in log_data_list]
        l1_ask_hist = [d.get('ask_price_l1') for d in log_data_list]
        optimal_spread_hist = [ask - bid if ask is not None and bid is not None else None for ask, bid in zip(opt_ask_hist, opt_bid_hist)]
        market_l1_spread_hist = [ask - bid if ask is not None and bid is not None else None for ask, bid in zip(l1_ask_hist, l1_bid_hist)]
        fig_spread_analysis.add_trace(go.Scatter(x=log_timestamps_hist, y=optimal_spread_hist, mode='lines', name='Optimal Spread'))
        fig_spread_analysis.add_trace(go.Scatter(x=log_timestamps_hist, y=market_l1_spread_hist, mode='lines', name='Market L1 Spread'))
        fig_spread_analysis.update_layout(title='Optimal Spread vs. Market L1 Spread', xaxis_title='Time (UTC)', yaxis_title='Spread', template="plotly_white", margin=dict(t=40,b=40,l=50,r=30))

        # Expected Utility Graph
        utility_hist = [d.get('calculated_max_expected_utility') for d in log_data_list]
        fig_expected_utility.add_trace(go.Scatter(x=log_timestamps_hist, y=utility_hist, mode='lines', name='Max Expected Utility'))
        fig_expected_utility.update_layout(title='Maximum Expected Utility', xaxis_title='Time (UTC)', yaxis_title='Utility', template="plotly_white", margin=dict(t=40,b=40,l=50,r=30))
        # Check for values crossing zero before applying symlog
        if any(u is not None and u > 0 for u in utility_hist) and any(u is not None and u < 0 for u in utility_hist):
            # fig_expected_utility.update_yaxes(type="symlog")
            fig_expected_utility.update_yaxes(type="log")


        # Innovation Graph
        # last_price_hist from log_data is equivalent to observed_prices_history from pf_filter, but might be more complete in log_data
        last_price_log_hist = [np.log(d.get('last_traded_price')) if d.get('last_traded_price') is not None and d.get('last_traded_price') > 0 else None for d in log_data_list]
        e_xt_hist_from_log = [d.get('E_Xt') for d in log_data_list] # E_Xt is already log price
        innovation_hist = [obs_log - est_log if obs_log is not None and est_log is not None else None for obs_log, est_log in zip(last_price_log_hist, e_xt_hist_from_log)]
        fig_innovation.add_trace(go.Scatter(x=log_timestamps_hist, y=innovation_hist, mode='lines', name='Innovation'))
        fig_innovation.add_hline(y=0, line_dash="dash", line_color="red")
        fig_innovation.update_layout(title='Particle Filter Innovation (log(Obs Mid) - E_Xt)', xaxis_title='Time (UTC)', yaxis_title='Innovation', template="plotly_white", margin=dict(t=40,b=40,l=50,r=30))

        # GMM Likelihoods Graph
        gmm_normal_hist = [d.get('avg_likelihood_normal') for d in log_data_list]
        gmm_jump_hist = [d.get('avg_likelihood_jump') for d in log_data_list]
        gmm_total_hist = [d.get('avg_total_predictive_likelihoods') for d in log_data_list]
        fig_gmm_likelihoods.add_trace(go.Scatter(x=log_timestamps_hist, y=gmm_normal_hist, mode='lines', name='Normal Likelihood'))
        fig_gmm_likelihoods.add_trace(go.Scatter(x=log_timestamps_hist, y=gmm_jump_hist, mode='lines', name='Jump Likelihood'))
        fig_gmm_likelihoods.add_trace(go.Scatter(x=log_timestamps_hist, y=gmm_total_hist, mode='lines', name='Total Likelihood'))
        fig_gmm_likelihoods.update_layout(title='GMM Likelihood Components', xaxis_title='Time (UTC)', yaxis_title='Log Likelihood', template="plotly_white", margin=dict(t=40,b=40,l=50,r=30))
        fig_gmm_likelihoods.update_yaxes(type="log")

    return fig_price, fig_vol, fig_vol_lambda, status_msg, page_title_text, orderbook_rows, pf_params_data, strategy_metrics_data, inventory_text, open_orders_text, fig_ess_resampling, fig_inventory_skew, fig_spread_analysis, fig_expected_utility, fig_innovation, fig_gmm_likelihoods

@app.callback(
    Output('risk-config-store', 'data'),
    Input('risk-apply-button',  'n_clicks'),
    State('risk-notional-input','value'),
    State('risk-qty-input',     'value'),
    State('risk-daily-loss-input','value'),
    State('risk-dd-input',      'value'),
    prevent_initial_call=True,
)
def save_risk_limits(n_clicks, notional, qty, daily_loss, dd):
    # 1) persist to config so subsequent runs start with these
    config.RISK_MAX_NET_NOTIONAL   = float(notional)
    config.RISK_MAX_POSITION_QTY   = float(qty)
    config.RISK_MAX_DAILY_LOSS     = float(daily_loss)
    config.RISK_MAX_INTRADAY_DD    = float(dd)
    # 2) push to the live RiskManager instance
    if risk_manager_instance:
        risk_manager_instance._max_notional   = float(notional)
        risk_manager_instance._max_qty        = float(qty)
        risk_manager_instance._max_daily_loss = float(daily_loss)
        risk_manager_instance._max_dd         = float(dd)
    return {
        'notional':    notional,
        'qty':         qty,
        'maint_margin': config.RISK_MAX_MAINT_MARGIN, 
        'daily_loss':  daily_loss,
        'dd':          dd,
    }

# ────────────────────────────────────────────────────────────────────────────
# 3) POPULATE THE “Current Risk Thresholds” DATATABLE
# ---------------------------------------------------------------------------
@app.callback(
    Output('risk-params-table', 'data'),
    Input('risk-config-store',  'data'),
    Input('interval-component', 'n_intervals'),
)
def display_risk_limits(cfg, _ticks):
    if not (inventory_manager_instance and risk_manager_instance):
        return [
            {'param':'Max Net Notional (USDT)','limit':cfg['notional'],'current':0,'alert':''},
            {'param':'Max Position Qty',       'limit':cfg['qty'],     'current':0,'alert':''},
            {'param':'Maint. Margin (USD)',    'limit':cfg.get('maint_margin', config.RISK_MAX_MAINT_MARGIN),'current':0,'alert':''},
            {'param':'Max Draw-down (USD)',    'limit':cfg['dd'],      'current':0,'alert':''},
        ]

    # live numbers ---------------------------------------------------
    mid_px  = risk_manager_instance.mid_price()
    inv_qty = abs(inventory_manager_instance.get_position())
    notional= inv_qty * mid_px if mid_px else 0.0

    summ    = inventory_manager_instance.get_account_summary()
    maint_m = summ["maint_margin"]

    realised= inventory_manager_instance.get_realised_pnl()
    unreal  = inventory_manager_instance.get_unrealised_pnl()
    pnl     = realised + unreal
    drawdn  = pnl - risk_manager_instance._peak_pnl

    def chip(curr, lim, inverse=False):
        usage = (lim - curr)/lim if inverse else curr/lim
        if usage >= 1.0: return 'BREACHED!'
        if usage >= 0.8: return 'WARNING!'
        return ''

    return [
        {'param':'Max Net Notional (USDT)','limit':cfg['notional'],
         'current':round(notional,0),'alert':chip(notional,cfg['notional'])},
        {'param':'Max Position Qty','limit':cfg['qty'],
         'current':round(inv_qty,4),'alert':chip(inv_qty,cfg['qty'])},
        {'param':'Maint. Margin (USD)','limit':cfg.get('maint_margin', config.RISK_MAX_MAINT_MARGIN),
         'current':round(maint_m,0),'alert':chip(maint_m,cfg.get('maint_margin', config.RISK_MAX_MAINT_MARGIN))},
        {'param':'Max Draw-down (USD)','limit':cfg['dd'],
         'current':round(-drawdn,0),'alert':chip(-drawdn,cfg['dd'])},
    ]
# ────────────────────────────────────────────────────────────────────────────
# 4) KEEP THE INPUT BOXES IN SYNC AFTER “Apply Risk Limits”
# ---------------------------------------------------------------------------
@app.callback(
    [
        Output('risk-notional-input', 'value'),
        Output('risk-qty-input',      'value'),
        Output('risk-daily-loss-input','value'),
        Output('risk-dd-input',       'value'),
    ],
    Input('risk-config-store', 'data'),
    prevent_initial_call=True,
)
def sync_inputs(data):
    return (
        data['notional'],
        data['qty'],
        data['daily_loss'],
        data['dd'],
    )
# --- Add this new callback anywhere in main.py ---
# ─────────────────────────────────────────────────────────────────────
# MANUAL RISK CONTROLS CALLBACK
# ---------------------------------------------------------------------
@app.callback(
    Output('manual-block-all-button', 'children'),
    Output('manual-block-bid-button', 'children'),
    Output('manual-block-ask-button', 'children'),
    Input('manual-block-all-button', 'n_clicks'),
    Input('manual-block-bid-button', 'n_clicks'),
    Input('manual-block-ask-button', 'n_clicks'),
    prevent_initial_call=True
)
def handle_manual_risk_buttons(all_clicks, bid_clicks, ask_clicks):
    ctx = dash.callback_context
    if not ctx.triggered or not risk_manager_instance:
        return dash.no_update, dash.no_update, dash.no_update

    button_id = ctx.triggered_id
    
    # --- Step 1: Perform the requested action ---
    if button_id == 'manual-block-all-button':
        # Toggle global block
        is_currently_allowed = risk_manager_instance.execution_permitted()
        risk_manager_instance.manual_block_all_quotes(block=is_currently_allowed)
    
    elif button_id == 'manual-block-bid-button':
        # Toggle bid block
        is_currently_blocked = risk_manager_instance.is_bid_blocked()
        risk_manager_instance.manual_block_side('BUY', block=not is_currently_blocked)

    elif button_id == 'manual-block-ask-button':
        # Toggle ask block
        is_currently_blocked = risk_manager_instance.is_ask_blocked()
        risk_manager_instance.manual_block_side('SELL', block=not is_currently_blocked)
        
    # --- Step 2: Determine the text for ALL buttons based on the NEW state ---
    
    # Set text for the 'All Quotes' button
    if not risk_manager_instance.execution_permitted():
        all_button_text = 'UNBLOCK ALL QUOTES'
    else:
        all_button_text = 'Block All Quotes'
    
    # Set text for the 'Bids' button
    if risk_manager_instance.is_bid_blocked():
        bid_button_text = 'Unblock Bids'
    else:
        bid_button_text = 'Block Bids'
        
    # Set text for the 'Asks' button
    if risk_manager_instance.is_ask_blocked():
        ask_button_text = 'Unblock Asks'
    else:
        ask_button_text = 'Block Asks'

    return all_button_text, bid_button_text, ask_button_text
# ────────────────────────────────────────────────────────────────────────────
# ACCOUNT INFO TABLE – refreshed every second with the main interval
# ---------------------------------------------------------------------------
@app.callback(
    Output('account-info-table', 'data'),
    Input('interval-component', 'n_intervals'),
)
def update_account_info(_):
    if inventory_manager_instance is None:
        return []
    try:
        inventory_manager_instance.update_position(strategy_instance.symbol)
        summary = inventory_manager_instance.get_account_summary()
    except Exception as e:
        logging.warning("Account query failed: %s", e)
        return []
    
    # ▼ These helpers may not exist yet; stubbed to 0.0 if missing
    equity   = summary["wallet_balance"] + summary["unrealized_profit"]
    upnl     = summary["unrealized_profit"]
    wbal     = summary["available_balance"]
    rpnl     = getattr(inventory_manager_instance,
                       "get_realised_pnl", lambda: 0.0)()
    pos_qty  = inventory_manager_instance.get_position()

    # mid-price for notional value
    mid_px = 0.0
    if risk_manager_instance and hasattr(risk_manager_instance, "_get_mid_price"):
        mid_px = risk_manager_instance.mid_price() if risk_manager_instance else 0.0

    pos_val = abs(pos_qty) * mid_px
    return [
        {'metric': 'Account Equity (USD)',      'value': f"{equity:,.2f}"},
        {'metric': 'Realised PnL (USDT)',        'value': f"{rpnl:,.2f}"},
        {'metric': 'Unrealised PnL (USDT)',      'value': f"{upnl:,.2f}"},
        {'metric': 'Position Qty',               'value': f"{pos_qty:,.4f}"},
        {'metric': 'Position Notional (USDT)',   'value': f"{pos_val:,.2f}"},
        {'metric': 'Wallet Baln (USDT)',         'value': f"{wbal:,.2f}"},
    ]
# ─────────────────────────────────────────────────────────────────────
# Latency table (updates every second)
# --------------------------------------------------------------------
@app.callback(
    Output('latency-table', 'data'),
    Input('interval-component', 'n_intervals'),
)
def update_latency_table(_n):
    if risk_manager_instance is None or collector_instance is None:
        return []

    # 1) ping latency
    ping_lat = collector_instance.get_last_ping_latency()
    # # 2) feed interval
    feed_gap = collector_instance.get_feed_staleness()

    # 3) decision + rtt from risk-manager
    md_lat, dec_lat, rtt_lat = risk_manager_instance.latest_latencies()

    def row(name, val, lim):
        alert = ''
        if val >= lim: alert = 'breach'
        elif val >= 0.75*lim: alert = 'warn'
        return {'metric':name,'value':f"{val*1000:.1f}",'alert':alert}

    return [
        row('Ping',      ping_lat,   config.MAX_PING_LATENCY_SEC),
        # row('MD Latency',  md_lat,     config.MAX_MD_LATENCY_SEC),            # TO BE SOLVED!!!!!
        row('Feed gap',  feed_gap, config.MAX_FEED_INTERVAL_SEC),
        row('Decision',  dec_lat,    config.MAX_DEC_LATENCY_SEC),
        row('Order RTT', rtt_lat,    config.MAX_RTT_LATENCY_SEC),
    ]


# >>> NEW ASYNC DRIVER FUNCTION >>>
async def _market_data_driver(
    collector: "AsyncOrderbookCollector",
    strategy: "MarketMakingStrategy"
) -> None:
    logging.info("Market data driver started.")
    while True:
        try:
            raw_msg = await collector.message_queue.get()
            # await collector.message_queue.get()
            # >>> FIX: Await the async strategy method <<<
            await strategy.process_orderbook_update()
        except asyncio.CancelledError:
            logging.info("Market data driver task cancelled."); break
        except Exception as e:
            logging.error(f"Error in market data driver: {e}", exc_info=True)
            await asyncio.sleep(5)

# --- Main Execution Flow ---
# >>> ASYNC PATCH: CONVERT THE MAIN FUNCTION TO ASYNC >>>
async def start_market_making_algorithm(symbol_to_collect, market_type):
    loop = asyncio.get_running_loop()
    global strategy_instance, collector_instance, inventory_manager_instance, order_execution_instance, risk_manager_instance

    api_key, api_secret = config.BINANCE_API_KEY, config.BINANCE_API_SECRET
    if not api_key or not api_secret: logging.error("API Key/Secret not found."); return

    inventory_manager_instance = InventoryManager(api_key, api_secret, loop=loop)
    order_execution_instance = OrderExecution(api_key, api_secret, loop=loop)
    await order_execution_instance.initialize()
    
    # 2) Initialize Strategy and the NEW Async Collector
    # We now use our new AsyncOrderbookCollector
    collector_instance = AsyncOrderbookCollector(
        symbol=symbol_to_collect,
        market_type=market_type
    )
    
    strategy_instance = MarketMakingStrategy(
        collector_instance, # Pass the collector instance as the 'exchange'
        symbol_to_collect,
        config,
        inventory_manager_instance,
        order_execution_instance
    )

    # 3) Initialize Risk Manager with async-compatible callbacks
    risk_manager_instance = RiskManager(
        get_md_latency=collector_instance.get_last_md_latency,
        get_dec_latency=strategy_instance.get_last_decision_latency,
        get_rtt_latency=order_execution_instance.get_last_rtt_latency,
        get_position=inventory_manager_instance.get_position,
        get_mid_price=lambda: (collector_instance.current_bids[0][0] + collector_instance.current_asks[0][0]) / 2 if collector_instance.current_bids and collector_instance.current_asks else float("nan"),
        get_realised_pnl=inventory_manager_instance.get_realised_pnl_async,
        get_unrealised_pnl=inventory_manager_instance.get_unrealised_pnl_async,
        cancel_all_quotes=order_execution_instance.cancel_all_strategy_orders_async,
    )
    strategy_instance.risk_manager = risk_manager_instance
    
    # --- LAUNCH ALL ASYNCIO TASKS ---
    loop = asyncio.get_running_loop()

    # Start the collector (which starts its own internal tasks)
    collector_instance.start(loop)
    
    # Start the market data driver task
    driver_task = loop.create_task(_market_data_driver(collector_instance, strategy_instance))

    # Start the risk manager's async monitor
    risk_task = loop.create_task(risk_manager_instance.monitor_async())

    # --- LOG FLUSHING (UNCHANGED LOGIC, ASYNC IMPLEMENTATION) ---
    async def periodic_flush_task():
        while True:
            await asyncio.sleep(config.LOGGING_FLUSH_INTERVAL_MINUTES * 60)
            flush_log_data_to_file()

    if config.LOGGING_FLUSH_INTERVAL_MINUTES > 0:
        flush_task = loop.create_task(periodic_flush_task())
    
    # Register shutdown flush (unchanged)
    atexit.register(flush_log_data_to_file)

    # --- LAUNCH DASH IN A SEPARATE THREAD ---
    # This part is crucial: Dash/Flask is not natively async, so we run it
    # in its own thread to prevent it from blocking our main asyncio loop.
    dash_thread = threading.Thread(
        target=lambda: app.run(debug=False, host="0.0.0.0", port=8050),
        daemon=True
    )
    dash_thread.start()
    logging.info("Dash web-app running at http://127.0.0.1:8050/")

    # --- WAIT FOR GRACEFUL SHUTDOWN ---
    try:
        await asyncio.gather(driver_task, risk_task)
    except KeyboardInterrupt:
        logging.info("Shutdown signal received.")
    finally:
        logging.info("Beginning graceful shutdown...")
        if 'flush_task' in locals() and not flush_task.done():
            flush_task.cancel()
        await collector_instance.stop()
        await order_execution_instance._rest_async.close()
        await inventory_manager_instance._rest_async.close()
        risk_manager_instance.stop() # This writes the final report
        logging.info("Application shutdown complete.")

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - [%(threadName)s] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    print("--- Real-time Binance Price & Volatility Estimator (Testnet) ---")
    
    # ... (parameter logging is unchanged) ...
    market_type = "futures"
    chosen_symbol = "solusdt"
    logging.info("Selected symbol: %s | market: %s", chosen_symbol.upper(), market_type)

    # --- START THE ASYNCIO EVENT LOOP ---
    try:
        asyncio.run(start_market_making_algorithm(chosen_symbol, market_type))
    except KeyboardInterrupt:
        logging.info("Exiting.")
# <<< ASYNC PATCH <<<