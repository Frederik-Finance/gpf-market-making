# Binance Market Making Bot

This is a sophisticated, high-frequency market-making bot designed for the Binance Futures market (testnet). It employs advanced statistical modeling to estimate the "true" price and volatility of an asset, allowing it to set optimal bid and ask quotes to maximize a utility function. The bot features a real-time web-based dashboard for monitoring its performance and internal state.

## Key Features

*   **Advanced Price Modeling**: Utilizes a particle filter with a stochastic volatility model (Ornstein-Uhlenbeck process) to get a robust estimate of the asset's fair value and volatility, separating the signal from market noise.
*   **Utility-Based Quoting**: Calculates optimal bid/ask spreads by maximizing a utility function, which incorporates risk aversion and inventory skew. This allows the strategy to be more aggressive when it has an edge and more conservative when managing risk.
*   **Asynchronous Architecture**: Built with Python's `asyncio` to handle high-frequency market data and order execution efficiently without being blocked by I/O operations.
*   **Real-time Monitoring Dashboard**: A web-based UI built with Plotly and Dash provides live visualizations of:
    *   Estimated true price vs. observed market price.
    *   Estimated volatility.
    *   Optimal quote placement.
    *   Particle filter internal states (e.g., Effective Sample Size, GMM Likelihoods).
    *   Inventory, PnL, and risk limit utilization.
*   **Comprehensive Risk Management**: Includes a dedicated risk manager that enforces limits on:
    *   Maximum position size (notional and quantity).
    *   Maximum daily loss and intraday drawdown.
    *   Latency monitoring for various components (market data, decision, order round-trip).
    *   The bot can automatically halt quoting if risk limits are breached.
*   **Intelligent Order Management**:
    *   **Stale Order Pruning**: Automatically cancels and replaces orders that are no longer optimal due to changes in the market or fair value estimate.
    *   **Order Capping**: Enforces a maximum number of open orders to manage exposure and API rate limits.
*   **Modular and Extensible Design**: The project is broken down into logical components (Exchange, Strategy, Execution, Inventory, Risk), making it easy to understand, maintain, and extend.

## Project Structure

```
.
├── exchange/           # Handles connection to Binance (WebSocket & REST)
├── market_making/      # Core logic for strategy, execution, inventory, and risk
├── data_analysis/      # (Not in use) Scripts for offline data analysis
├── main.py             # Main entry point for the application
├── config.py           # All strategy, risk, and model parameters
├── requirements.txt    # Python dependencies
└── .env.example        # Example for environment variables
```

## Documentation

For a detailed explanation of the mathematical models and strategy used in this bot, please see the full report:

[PF_MM_Report.pdf](documentation/PF_MM_Report.pdf)

## Authors

This project was a collaborative effort by:

*   [Ting-Heng Wu](https://github.com/tingheng-wu)

## Setup & Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd Binance_MM_Bot
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Create environment file:**
    Copy the example `.env` file:
    ```bash
    cp .env.example .env
    ```

4.  **Configure API Keys:**
    Open the `.env` file and add your Binance Testnet API key and secret:
    ```
    BINANCE_API_KEY="your_testnet_api_key"
    BINANCE_API_SECRET="your_testnet_api_secret"
    ```

## Configuration

The primary configuration for the bot is located in `config.py`. This file allows you to tune all aspects of the bot's behavior, including:

*   **Particle Filter Parameters**: `N_PARTICLES`, `OU_KAPPA_PRICE`, `OU_THETA_VOL`, etc.
*   **Strategy Parameters**: `ALPHA_RISK_AVERSION`, `INVENTORY_SKEW_SENSITIVITY`, `OPTIMAL_SPREAD_MAX_BPS`, etc.
*   **Risk Management Limits**: `RISK_MAX_NET_NOTIONAL`, `RISK_MAX_DAILY_LOSS`, etc.
*   **Order Management**: `MAX_TOTAL_OPEN_ORDERS`, `STALE_ORDER_AGE_SECONDS`, etc.

Parameters can also be set in the `.env` file, and they will override the defaults in `config.py`.

## Usage

1.  **Run the bot:**
    ```bash
    python main.py
    ```

2.  **Access the Dashboard:**
    Open your web browser and navigate to `http://127.0.0.1:8050` to view the real-time monitoring UI.

## Disclaimer

This bot is provided for educational and research purposes and is configured to run on the **Binance Testnet**. It is not intended for use on the live market without significant further testing and validation. Trading cryptocurrencies involves substantial risk. Use this software at your own risk.
