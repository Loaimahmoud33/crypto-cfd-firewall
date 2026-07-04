# Crypto CFD Broker Spread Validator (Cross-Venue Firewall)

This tool acts as an institutional-grade firewall against "synthetic markups" on Crypto CFDs. It cross-references a price-maker's order flow (e.g., Binance CVD/OBI) with a CFD broker's quotes (e.g., Pepperstone via MT5) to calculate the true realized edge net of dynamic spreads.

## Why this exists?
During high-frequency quantitative testing, we discovered that illiquid altcoin CFDs (e.g., DOT, ADA) carry a near-constant synthetic markup from brokers (up to 300+ bps), structurally destroying any microstructure edge. This script scientifically validates whether a statistical edge survives the broker's actual dynamic spread over specific time horizons.

## Core Features
- **Perfect Timestamp Alignment:** Merges datasets precisely on the minute/second.
- **Dynamic Spread Subtraction:** Uses actual realized spread from the MT5 tick/M1 data.
- **Horizon Sweeps:** Tests signal predictive power across 1m, 3m, 5m, and 10m horizons.

## Requirements
- Python 3.9+
- MetaTrader 5 terminal running and logged in.
- Pandas, Numpy, Statsmodels.
