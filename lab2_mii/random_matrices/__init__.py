# Экспорт основных функций пакета
from .analysis import (
    wigner_surmise,
    get_unfolded_spacings,
    generate_goe_matrix,
    analyze_ensemble,
    analytic_sign_2x2,
)

__all__ = [
    'wigner_surmise',
    'get_unfolded_spacings',
    'generate_goe_matrix',
    'analyze_ensemble',
    'analytic_sign_2x2',
]