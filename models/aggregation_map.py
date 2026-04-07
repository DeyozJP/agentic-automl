import pandas as pd

AGGREGATION_MAP = {
    # Sales / Revenue / Demand
    "sales": "sum",
    "revenue": "sum",
    "units_sold": "sum",
    "orders_count": "sum",
    "demand": "sum",

    # Price / Rate / Index
    "stock_price": "last",
    "closing_price": "last",
    "temperature": "mean",
    "cpi_index": "last",
    "exchange_rate": "last",
    
    # Inventory / Stock Level
    "inventory": "last",
    "stock_level": "last",
    "cash_balance": "last",

    # Counts / Events
    "website_visits": "sum",
    "incidents": "sum",
    "tickets": "sum",
    "active_users": "max",  # or 'last' depending on goal

    # Percentages / Ratios / Rates
    "conversion_rate": "mean",
    "click_through_rate": "mean",
    "occupancy_rate": "mean",
    
    # Sensor / IoT Data
    "humidity": "mean",
    "pressure": "mean",
    "speed": "mean",
    "max_temperature": "max",
    "min_temperature": "min",

    # Health / Epidemiology
    "new_cases": "sum",
    "hospital_occupancy": "last",
    "recoveries": "sum",

    # Finance / Banking
    "cash_flow": "sum",
    "balance": "last",
    "transactions_count": "sum"
}


FREQ_MAP = {
    "D": lambda h: pd.Timedelta(days=h),
    "W": lambda h: pd.Timedelta(weeks=h),
    "H": lambda h: pd.Timedelta(hours=h),
    "ME": lambda h: pd.DateOffset(months=h),
    "MS": lambda h: pd.DateOffset(months=h),
    "Q": lambda h: pd.DateOffset(months=3*h),
}


EXPECTED_COUNTS = {
    "H": 24,
    "W": 7,
    "ME": 28,
    "MS": 28,
    "D": 1
}

LAG_MAP = {
    "H": [1,2,3,6,12,24],
    "D": [1,2,3,7,14,28],
    "W": [1,2,4,8,12],
    "ME": [1,3,6,12],
    "MS": [1,3,6,12]
}

ROLLING_MAP = {
    "H": [24, 168],
    "D": [3, 7, 14,30],
    "W": [3, 7, 14],
    "ME": [3,6,12],
    "MS": [3,6,12]
}