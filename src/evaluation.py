import numpy as np
import pandas as pd

def total_gain(data_frame: pd.DataFrame, treshold: float) -> pd.DataFrame:
    data_frame = data_frame.copy()
    data_frame["Direction"] = 0
    data_frame["Direction"] = np.select(
        condlist=[
            data_frame["Defuzzification"] < treshold,
            data_frame["Defuzzification"] >= treshold
        ], choicelist=[-1, 1], default=0
    )
    
    # Forward fill 0s
    data_frame['Direction'] = data_frame['Direction'].replace(to_replace=0, method='ffill')
    
    # Calculate Enter Price (Price at change of direction)
    data_frame['Enter_price'] = data_frame.loc[data_frame['Direction']!=data_frame['Direction'].shift(1), 'Close']
    data_frame['Enter_price'] = data_frame['Enter_price'].fillna(method="ffill")
    
    data_frame.dropna(inplace=True)
    
    # Logic for Long positions
    data_frame['Long'] = np.select(
        condlist=[
            (data_frame['Direction'] > 0) & (data_frame['Direction'].shift(1) != 0) & \
            (data_frame['Direction'].shift(1).notna()) & \
            (data_frame['Direction'].shift(-1) < 0)
        ], choicelist=[
            ((data_frame["Enter_price"].shift(-1) - data_frame["Enter_price"])/data_frame["Enter_price"])*100,
        ], default=0
    )
    
    # Logic for Short positions
    data_frame['Short'] = np.select(
        condlist=[
            (data_frame['Direction'] < 0) & (data_frame['Direction'].shift(1) != 0) & \
            (data_frame['Direction'].shift(1).notna()) & \
            (data_frame['Direction'].shift(-1) > 0)
        ], choicelist=[
            ((data_frame["Enter_price"] - data_frame["Enter_price"].shift(-1))/data_frame["Enter_price"])*100
        ], default=0
    )
    
    data_frame['Equity_long'] = data_frame['Long'].cumsum()
    data_frame['Equity_short'] = data_frame['Short'].cumsum()
    data_frame['Gain'] = data_frame['Equity_long'] + data_frame['Equity_short']
    
    return data_frame

def calculate_sharpe_ratio(returns, risk_free_rate=0.03):
    excess_returns = returns - risk_free_rate
    avg_excess_return = np.mean(excess_returns)
    std_excess_return = np.std(excess_returns)
    if std_excess_return == 0:
        return 0
    return avg_excess_return / std_excess_return
