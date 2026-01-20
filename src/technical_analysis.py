import pandas as pd
import pandas_ta as ta

def technical_append(time_series: pd.DataFrame, indicator: list) -> pd.DataFrame:
    """
    Appends technical indicators (STO, RSI, MACD) to the time series data.
    """
    time_series = time_series.copy()
    
    # Stochastic Oscillator
    if 'STO' in indicator:
        STO_k = 14
        STO_d = 3
        
        # Calculate Stochastic Oscillator
        # Note: pandas_ta stoch returns two columns: STOCHk_... and STOCHd_...
        stoch = time_series.ta.stoch(high='High', low='Low', k=STO_k, d=STO_d)
        time_series = pd.concat([time_series, stoch], axis=1)
        
        # Rename/Cleanup
        k_col = f'STOCHk_{STO_k}_{STO_d}_{STO_d}'
        d_col = f'STOCHd_{STO_k}_{STO_d}_{STO_d}'
        
        if d_col in time_series.columns:
            del time_series[d_col]
        if k_col in time_series.columns:
            time_series = time_series.rename(columns={k_col: 'STO'})

        # Filter columns if STO was processed (mimicking original logic)
        # Original code filtered to Date, Close, STO here.
        # We must ensure we don't lose columns needed for RSI/MACD if they are calculated later.
        # However, RSI and MACD only need 'Close', which is preserved.
        cols_to_keep = ['Date', 'Close', 'STO']
        # If columns don't exist, this will error, but we assume STO creation was successful.
        time_series = time_series[cols_to_keep]

    # RSI
    if 'RSI' in indicator:
        rsi_length = 14
        rsi = time_series.ta.rsi(close='Close', length=rsi_length)
        time_series = pd.concat([time_series, rsi], axis=1)
        time_series = time_series.rename(columns={f'RSI_{rsi_length}': 'RSI'})

    # MACD
    if 'MACD' in indicator:
        MACD_fast = 12
        MACD_slow = 26
        MACD_signal = 9
        macd = time_series.ta.macd(close='Close', fast=MACD_fast, slow=MACD_slow, signal=MACD_signal)
        time_series = pd.concat([time_series, macd], axis=1)
        
        # The macd result has 3 columns: MACD_..., MACDh_..., MACDs_...
        # We want MACDh (Histogram) renamed to MACD as per original logic? 
        # Wait, original code:
        # del time_series[f'MACDs_{MACD_fast}_{MACD_slow}_{MACD_signal}']
        # del time_series[f'MACD_{MACD_fast}_{MACD_slow}_{MACD_signal}']
        # time_series = time_series.rename(columns={f'MACDh_{MACD_fast}_{MACD_slow}_{MACD_signal}':'MACD'})
        # MACDh is the histogram. MACD is the line. MACDs is the signal line.
        # It seems the author wanted the Histogram? Let's stick to original code.
        
        m_col = f'MACD_{MACD_fast}_{MACD_slow}_{MACD_signal}'
        h_col = f'MACDh_{MACD_fast}_{MACD_slow}_{MACD_signal}'
        s_col = f'MACDs_{MACD_fast}_{MACD_slow}_{MACD_signal}'
        
        if s_col in time_series.columns:
            del time_series[s_col]
        if m_col in time_series.columns:
            del time_series[m_col]
        if h_col in time_series.columns:
            time_series = time_series.rename(columns={h_col: 'MACD'})

    return time_series.dropna().reset_index(drop=True)
