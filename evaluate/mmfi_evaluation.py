import numpy as np

__all__ = ["compute_similarity_transform", "calulate_error", "evaluate_predictions", "evaluate_predictions_mm"]


def compute_similarity_transform(X, Y, compute_optimal_scale=False):
    """Similarity-align Y to X using the MMFi benchmark's Procrustes convention."""
    mu_x, mu_y = X.mean(0), Y.mean(0)
    x0, y0 = X - mu_x, Y - mu_y
    norm_x, norm_y = np.linalg.norm(x0), np.linalg.norm(y0)
    eps = 1e-12
    if norm_x <= eps or norm_y <= eps:
        rotation = np.eye(X.shape[-1])
        scale = 0.0 if compute_optimal_scale else 1.0
        aligned = scale * y0 @ rotation + mu_x
        if compute_optimal_scale:
            d = 0.0 if norm_x <= eps else 1.0
        else:
            d = float("inf") if norm_x <= eps < norm_y else (0.0 if norm_x <= eps else 1.0)
        translation = mu_x - scale * mu_y @ rotation
        return float(d), aligned, rotation, scale, translation

    ss_x, ss_y = norm_x ** 2, norm_y ** 2
    u, singular, vt = np.linalg.svd((x0 / norm_x).T @ (y0 / norm_y), full_matrices=False)
    v = vt.T
    sign = np.sign(np.linalg.det(v @ u.T))
    correction = np.eye(X.shape[-1])
    correction[-1, -1] = sign
    rotation = v @ correction @ u.T
    trace = np.sum(singular * np.diag(correction))
    if compute_optimal_scale:
        scale = trace * norm_x / norm_y
        d = 1.0 - trace ** 2
    else:
        scale = 1.0
        d = 1.0 + ss_y / ss_x - 2.0 * trace * norm_y / norm_x
    aligned = scale * y0 @ rotation + mu_x
    translation = mu_x - scale * mu_y @ rotation
    return float(d), aligned, rotation, scale, translation


def calulate_error(preds, gts):
    """Compatibility name retained from the MMFi evaluation code."""
    errors = np.linalg.norm(preds - gts, axis=-1)
    pa_errors = []
    for pred, gt in zip(preds, gts):
        _, aligned, _, _, _ = compute_similarity_transform(gt, pred, True)
        pa_errors.append(np.linalg.norm(aligned - gt, axis=-1))
    return float(errors.mean()), float(np.asarray(pa_errors).mean())


def evaluate_predictions(predictions, ground_truths):
    predictions = np.asarray(predictions, dtype=np.float64)
    ground_truths = np.asarray(ground_truths, dtype=np.float64)
    if predictions.shape != ground_truths.shape or predictions.ndim != 3 or predictions.shape[-1] != 3:
        raise ValueError("predictions and ground_truths must have identical shape [N, J, 3]")
    if predictions.shape[0] == 0 or predictions.shape[1] != 17:
        raise ValueError("expected non-empty sequences of 17 XYZ joints")
    if not np.isfinite(predictions).all() or not np.isfinite(ground_truths).all():
        raise ValueError("predictions and ground_truths must be finite")
    if np.array_equal(predictions, ground_truths):
        return 0.0, 0.0
    return calulate_error(predictions, ground_truths)


def evaluate_predictions_mm(predictions, ground_truths):
    """Return MPJPE and PA-MPJPE in millimetres."""
    mpjpe, pa_mpjpe = evaluate_predictions(predictions, ground_truths)
    return mpjpe * 1000.0, pa_mpjpe * 1000.0
