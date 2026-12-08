__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "02-12-2026"

from typing import Callable, Union

import numpy as np


def constantfn(val: Union[int, float]) -> Callable[[Union[float, np.ndarray]], Union[int, float]]:
    """
    Creates a constant-valued function.
    
    The returned function ignores its input and always returns the specified constant value. The function is
    vectorized so that it can be applied to both scalar inputs and NumPy arrays.

    Input:
    - val (int or float)    : Constant value returned by the function

    Output:
    - Callable[[float or np.ndarray], int or float] Function that returns "val" for any input.
    """
    return np.vectorize(lambda _: val)
