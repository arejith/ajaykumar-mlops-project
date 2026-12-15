from src.core.config import MIN_AUC_GAIN

def should_promote(
        champion_auc: float,
        challenger_auc : float,
        min_gain : float = MIN_AUC_GAIN) -> bool:

    return challenger_auc - champion_auc >= min_gain - 1e-12 

