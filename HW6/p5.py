import functions as f
import numpy as np
import matplotlib.pyplot as plt

def ellipse_upper(x:float) -> float:
    """The function y(x) that describes the upper half of an ellipse with semi-major axis=2 and semi-minor axis=1
        Args:
            x (float): x
        Returns:
            float: y(x) = ``sqrt(1-x^2/4)``
    """
    return np.sqrt(1 - x ** 2 / 4)

def ellipse_area() -> None:
    """Calculates and logs the area of an ellipse with semi-major axis=2 and semi-minor axis=1 onto the terminal."""
    print(f'Area: {f.mcint(ellipse_upper, -2, 2, 1000) * 2}')

ellipse_area()
