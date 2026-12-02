"""Use Optuna to find the quantization settings with the lowest orientation error.

Run from ``tuning/color_quant/``; the dataset is set in ``corner_testing_main.py``.
"""

import optuna
from corner_testing_main import test_detect_corners

# Settings

# This number represents the angle difference we assign to corner detection with no orientation output
# In other words: a high number represents high punishment for not identifying an orientation (and low => little punishment)
NO_ORIENTATION_SCORE = 40  # ~45
NUMBER_OF_TRIALS = 50  # ~100
# *** Change settings for dirrectory in corner_testing_main.py


def objective(trial: optuna.Trial) -> float:
    """Score one set of Optuna-suggested quantization settings on the labeled dataset.

    Optuna calls this once per trial to search for the best color quant settings.

    Args:
        trial: The Optuna trial that suggests the weights (0.0 to 1.0) and the
            area threshold (integer, 4 to 16) for this run.

    Returns:
        float: The average squared angle error across all labeled frames, in
            degrees squared. Lower is better.

    Raises:
        ZeroDivisionError: If the dataset folder contains no labeled images.
    """
    params = {
        # 'threshold': trial.suggest_float('threshold', 18, 20),
        "threshold": 19.0,
        "l_weight": trial.suggest_float("l_weight", 0, 1.0),
        "rg_weight": trial.suggest_float("rg_weight", 0, 1.0),
        "by_weight": trial.suggest_float("by_weight", 0, 1.0),
        "area_threshold": trial.suggest_int("area_threshold", 4, 16),
        "display_images": False,
        "no_orientation_score": NO_ORIENTATION_SCORE,
    }
    return test_detect_corners(**params)


study = optuna.create_study(direction="minimize")  # Optuna minimizes by default
study.optimize(objective, n_trials=NUMBER_OF_TRIALS)
print(study.best_params)
