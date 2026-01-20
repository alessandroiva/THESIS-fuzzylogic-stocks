import pandas as pd
import matplotlib.pyplot as plt
import time
from src.utils import read_series, train_test_split
from src.technical_analysis import technical_append
from src.fuzzy_logic import get_levels, Defuzzification
from src.evaluation import total_gain
from src.optimization import Optimizer

def main():
    list_series = ['American Express', 'AMGEN', 'Apple', 'Chevron', 'CISCO', '3M']
    results = {}

    for index, stock_name in enumerate(list_series):
        print(f"\nProcessing {stock_name}...")
        
        # 1. Load Data
        df = read_series(stock_name)
        
        # 2. Add Technical Indicators
        list_indicators = ['RSI', 'MACD', 'STO']
        technical_indicators = technical_append(df, list_indicators)
        
        # 3. Split Data
        split_percentage = 0.8
        train = train_test_split(technical_indicators, split_percentage, 'train')
        
        # 4. Define Initial Parameters (Genetic Algorithm Init)
        # Using logic from original script to generate initial population
        
        MACD_range = [int(train['MACD'].min()), int(train['MACD'].max())]
        
        # Calculate initial levels helper
        # Logic copied from original script to seed GA
        
        # RSI
        RSI_range = [0, 100]
        RSI_Low, RSI_Med, RSI_High = get_levels(RSI_range[0], RSI_range[1])

        # MACD (using train range)
        MACD_Low, MACD_Med, MACD_High = get_levels(MACD_range[0], MACD_range[1])

        # STO
        STO_range = [0, 100]
        STO_Low, STO_Med, STO_High = get_levels(STO_range[0], STO_range[1])

        threshold = 0
        
        # Construct initial solution gene
        # Order: RSI params (Low, Med, High), MACD params, STO params, Threshold
        # Each level has start/end (2 params). 3 levels * 2 params = 6 params per indicator.
        # 3 indicators * 6 = 18 params. + 1 threshold = 19 params.
        
        gene = [
            RSI_Low[0], RSI_Low[1], RSI_Med[0], RSI_Med[1], RSI_High[0], RSI_High[1],
            MACD_Low[0], MACD_Low[1], MACD_Med[0], MACD_Med[1], MACD_High[0], MACD_High[1],
            STO_Low[0], STO_Low[1], STO_Med[0], STO_Med[1], STO_High[0], STO_High[1],
            threshold
        ]
        
        # Create population (2 identical individuals as start, per original code)
        initial_solution = [gene, gene]
        
        # 5. Run Optimization
        optimizer = Optimizer(train, MACD_range)
        print("Starting GA optimization...")
        start_time = time.time()
        
        ga_instance = optimizer.run_optimization(initial_solution, num_generations=2, num_parents_mating=2)
        
        end_time = time.time()
        print(f"Optimization completed in {end_time - start_time:.2f} seconds")
        
        # Get best solution
        solution, solution_fitness, solution_idx = ga_instance.best_solution()
        print(f"Best Fitness: {solution_fitness}")
        
        # 6. Test Model
        test_frame = train_test_split(technical_indicators, split_percentage, 'test')
        
        # Run Defuzzification on Test Set with Best Parameters
        # Note: We must pass the same MACD_range used in training to keep logic consistent?
        # Or recalculate for test? Original code: `test = Defuzzification(test_frame,solution)`
        # In original Defuzzification, if range not passed, it inferred from data.
        # But ranges define the fuzzy sets. If test data has different range, sets shift.
        # Ideally, fuzzy sets should be fixed based on TRAINING data.
        # So we pass MACD_range (from train) to Defuzzification.
        
        processed_test = Defuzzification(test_frame, solution, MACD_range_vals=MACD_range)
        
        # Evaluate Total Gain (Combining Train and Test for full plot?)
        # Original code: `Final_frame = total_gain(pd.concat([train,test]),solution[-1])`
        # Wait, `Defuzzification` returns the frame with 'Defuzzification' column.
        # We need to run Defuzzification on TRAIN as well with best solution to get the full picture?
        # Original code ran Defuzzification on test_frame, then concatenated train (which? train was last modified in fitness func?)
        # Actually in original code `train` variable holds the original technical_indicators split.
        # Defuzzification returns a COPY with new column.
        # So we need to process both train and test with the optimal solution.
        
        processed_train = Defuzzification(train, solution, MACD_range_vals=MACD_range)
        final_frame = total_gain(pd.concat([processed_train, processed_test]), solution[-1])
        
        results[stock_name] = final_frame
        
        # Save results
        final_frame.to_csv(f'{stock_name}_result.csv')
        print(f"Saved results to {stock_name}_result.csv")

        # Optional: Plotting (Simplified)
        # We can implement plotting here or separately.
        
    return results

if __name__ == "__main__":
    main()
