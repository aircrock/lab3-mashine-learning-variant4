"""Парная, множественная и нелинейная регрессии."""

from .config import FEATURE_NAMES
from .evaluation import calculate_metrics

import numpy as np
from scipy.optimize import curve_fit
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures


def fit_linear_regression(features, targets, train_mask, columns, restore_scale):
    """Линейная регрессия по одному или нескольким признакам."""
    model = LinearRegression().fit(
        features[train_mask][:, columns], targets[train_mask, 0]
    )
    prediction = restore_scale(model.predict(features[:, columns]))
    params = {'features': [FEATURE_NAMES[i] for i in columns]}
    coefficients = {
        'intercept': float(model.intercept_),
        'coef': model.coef_.tolist(),
    }
    return prediction, params, coefficients


def polynomial_function(z, *coefficients):
    return np.asarray(z).T @ np.array(coefficients)


def polynomial_jacobian(z, *coefficients):
    return np.asarray(z).T


def fit_nonlinear_regression(features, targets, Y, train_mask, val_mask,
                             restore_scale):
    """Подбор полинома 2-й или 3-й степени через scipy.curve_fit."""
    candidates = []
    for degree in (2, 3):
        polynomial = PolynomialFeatures(degree=degree)
        transformed = polynomial.fit_transform(features)
        coefficients, _ = curve_fit(
            polynomial_function,
            transformed[train_mask].T,
            targets[train_mask, 0],
            p0=np.zeros(transformed.shape[1]),
            jac=polynomial_jacobian,
            method='trf',
            max_nfev=500,
        )
        prediction = restore_scale(
            polynomial_function(transformed.T, *coefficients)
        )
        score = calculate_metrics(Y[val_mask], prediction[val_mask])[0]
        candidates.append((score, degree, prediction, coefficients, polynomial))

    _, degree, prediction, coefficients, polynomial = min(
        candidates, key=lambda candidate: candidate[0]
    )
    params = {'degree': degree, 'terms': len(coefficients)}
    fitted_coefficients = {
        'terms': polynomial.get_feature_names_out(FEATURE_NAMES).tolist(),
        'coef': coefficients.tolist(),
    }
    attempts = [[candidate[1], candidate[0]] for candidate in candidates]
    return prediction, params, fitted_coefficients, attempts
