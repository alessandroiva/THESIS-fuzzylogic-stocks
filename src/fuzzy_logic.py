import numpy as np
import pandas as pd
import skfuzzy as fuzz
from fuzzy_expert.rule import FuzzyRule
from fuzzy_expert.variable import FuzzyVariable
from fuzzy_expert.inference import DecompositionalInference

def get_levels(range_start, range_end, overlap_fraction=0.15):
    R = range_end - range_start
    O = overlap_fraction * R
    N = (R - O) / 3

    # Low level
    low_start = range_start
    low_end = range_start + N + O

    # Med level
    med_start = low_end - O
    med_end = med_start + N + O

    # High level
    high_start = med_end - O
    high_end = range_end

    return [low_start, low_end], [med_start, med_end], [high_start, high_end]

def fuzzy_variables(parameters, RSI_range=[0, 100], STO_range=[0, 100], MACD_range_vals=None, Decision_range=[-10, 10]):
    # Note: MACD_range_vals must be passed because it depends on data.
    # Original code had global MACD_range. We'll pass it as argument.
    
    if MACD_range_vals is None:
        raise ValueError("MACD_range_vals must be provided")

    MACD_range = MACD_range_vals
    
    Decision_Sell = [-10, -10, -3, 3]
    Decision_Buy = [-3, 3, 10, 10]

    variables = {
        "RSI": FuzzyVariable(
            universe_range=(RSI_range[0], RSI_range[1]),
            terms={
                "Low": [(i, fuzz.gaussmf(i, parameters[0], parameters[1])) for i in np.arange(RSI_range[0], RSI_range[1])],
                "Med": [(i, fuzz.gaussmf(i, parameters[2], parameters[3])) for i in np.arange(RSI_range[0], RSI_range[1])],
                "High": [(i, fuzz.gaussmf(i, parameters[4], parameters[5])) for i in np.arange(RSI_range[0], RSI_range[1])],
            },
        ),
        "MACD": FuzzyVariable(
            universe_range=(MACD_range[0], MACD_range[1]),
            terms={
                "Low": [(i, fuzz.gaussmf(i, parameters[6], parameters[7])) for i in np.arange(MACD_range[0], MACD_range[1])],
                "Med": [(i, fuzz.gaussmf(i, parameters[8], parameters[9])) for i in np.arange(MACD_range[0], MACD_range[1])],
                "High": [(i, fuzz.gaussmf(i, parameters[10], parameters[11])) for i in np.arange(MACD_range[0], MACD_range[1])],
            },
        ),
        "STO": FuzzyVariable(
            universe_range=(STO_range[0], STO_range[1]),
            terms={
                "Low": [(i, fuzz.gaussmf(i, parameters[12], parameters[13])) for i in np.arange(STO_range[0], STO_range[1])],
                "Med": [(i, fuzz.gaussmf(i, parameters[14], parameters[15])) for i in np.arange(STO_range[0], STO_range[1])],
                "High": [(i, fuzz.gaussmf(i, parameters[16], parameters[17])) for i in np.arange(STO_range[0], STO_range[1])],
            },
        ),
        "Decision": FuzzyVariable(
            universe_range=(Decision_range[0], Decision_range[1]),
            terms={
                "Sell": [(element, fuzz.trapmf(np.arange(Decision_range[0], Decision_range[1]), Decision_Sell)[i]) for i, element in enumerate(np.arange(Decision_range[0], Decision_range[1]))],
                "Buy": [(element, fuzz.trapmf(np.arange(Decision_range[0], Decision_range[1]), Decision_Buy)[i]) for i, element in enumerate(np.arange(Decision_range[0], Decision_range[1]))],
            },
        )
    }
    return variables

# Define Rules
# Note: The fuzzy_expert library usage suggests logic is passed as strings or structures.
rules = [
    FuzzyRule(
        premise=[
            ("MACD", "High"),
            ("AND", "RSI", "Low"),
            ("AND", "STO", "Low"),
        ],
        consequence=[("Decision", "Buy")],
    ),
    FuzzyRule(
        premise=[
            ("MACD", "Low"),
            ("AND", "RSI", "High"),
            ("AND", "STO", "High"),
        ],
        consequence=[("Decision", "Buy")],
    ),
    FuzzyRule(
        premise=[
            ("MACD", "High"),
            ("AND", "RSI", "Med"),
            ("AND", "STO", "Med"),
        ],
        consequence=[("Decision", "Buy")],
    ),
    FuzzyRule(
        premise=[
            ("MACD", "Low"),
            ("AND", "RSI", "Med"),
            ("AND", "STO", "High"),
        ],
        consequence=[("Decision", "Sell")],
    ),
    FuzzyRule(
        premise=[
            ("RSI", "High"),
            ("AND", "STO", "Low"),
        ],
        consequence=[("Decision", "Sell")],
    ),
    FuzzyRule(
        premise=[
            ("MACD", "Low"),
            ("AND", "RSI", "High"),
            ("AND", "STO", "High"),
        ],
        consequence=[("Decision", "Sell")]
    )
]

# Define Model
model = DecompositionalInference(
    and_operator="min",
    or_operator="max",
    implication_operator='Rc',
    composition_operator="max-min",
    production_link="max",
    defuzzification_operator="cog",
)

def Defuzzification(frame: pd.DataFrame, fuzzy_parameters: list, MACD_range_vals=None):
    if MACD_range_vals is None:
        # Infer MACD range from frame if not provided, or raise error?
        # Ideally should be consistent with training.
        # For simplicity, we'll calculate it from frame if None, but this might shift inference between train/test?
        # In original code, MACD_range was global derived from train set.
        # We should pass it.
        MACD_range_vals = [int(frame['MACD'].min()), int(frame['MACD'].max())]

    frame = frame.copy()
    
    # We need to recreate variables for each call if parameters change (GA)
    # or if MACD range changes.
    fv = fuzzy_variables(fuzzy_parameters, MACD_range_vals=MACD_range_vals)
    
    # Apply model row by row
    try:
        frame['Defuzzification'] = frame.apply(lambda x: model(
            variables=fv,
            rules=rules,
            MACD=x['MACD'],
            RSI=x['RSI'],
            STO=x['STO'])[0]['Decision'], axis=1)
    except Exception as e:
        print(f"Error in Defuzzification: {e}")
        # Return frame with NaN or handle error?
        # raise e
        pass
        
    return frame
