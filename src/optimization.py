from pygad import GA
from src.fuzzy_logic import Defuzzification
from src.evaluation import total_gain, calculate_sharpe_ratio

class Optimizer:
    def __init__(self, train_data, MACD_range):
        self.train_data = train_data
        self.MACD_range = MACD_range

    def fitness_func(self, ga_instance, list_param, solution_idx):
        # Wrapper to match PyGAD signature. list_param is the solution being evaluated.
        # Note: PyGAD passes (ga_instance, solution, solution_idx)
        
        # Perform defuzzification
        train_frame = Defuzzification(self.train_data, list_param, MACD_range_vals=self.MACD_range)
        
        # Calculate total gain
        # The last parameter in list_param is the threshold
        threshold = list_param[-1]
        
        result_frame = total_gain(train_frame, threshold)
        if len(result_frame) == 0:
             return -9999 # Penalty for empty result

        total_gain_value = result_frame['Gain'].iloc[-1]
        
        # Calculate returns
        returns = result_frame['Close'].pct_change().dropna()
        
        # Calculate Sharpe ratio
        sharpe_ratio = calculate_sharpe_ratio(returns)
        
        # Weighted fitness
        weight_gain = 0.7
        weight_sharpe = 0.3
        
        fitness_value = (weight_gain * total_gain_value) + (weight_sharpe * sharpe_ratio)
        
        return fitness_value

    def run_optimization(self, initial_solution, num_generations=2, num_parents_mating=2):
        ga = GA(
            num_generations=num_generations,
            initial_population=initial_solution,
            num_parents_mating=num_parents_mating,
            fitness_func=self.fitness_func
        )
        
        ga.run()
        return ga
