import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        eps = 1e-7
        y_pred_clipped = np.clip(y_pred, eps, 1.0-eps)
        sample_loss = -(y_true * np.log(y_pred_clipped) + (1.0 - y_true) * np.log(1.0 - y_pred_clipped))

        return round(float(np.mean(sample_loss)), 4)

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        eps = 1e-7
        y_pred_clipped = np.clip(y_pred, eps, 1.0 - eps)
        sample_loss = -np.sum(y_true * np.log(y_pred_clipped) ,axis = 1)

        return round(float(np.mean(sample_loss)), 4)


        
