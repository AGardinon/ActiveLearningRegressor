#!

import numpy as np
from scipy.stats import norm
from scipy.spatial import cKDTree
from activereg.mlmodel import MLModel, MultiPropertyMLModel
from activereg.sampling import sample_landscape

# --------------------------------------------------------------
# Generic landscape sampling and penalization functions
# --------------------------------------------------------------

def highest_landscape_selection(
    landscape: np.ndarray, 
    percentile: int = 80,
    min_points: int = 50,
    max_points: int = 500
    ) -> np.ndarray:
    """Select the top percentile of the landscape with bounds on number of points.

    Args:
        landscape (np.ndarray): Input landscape array.
        percentile (int, optional): Percentile threshold for selection. Defaults to 80.
        min_points (int, optional): Minimum number of points to select. Defaults to 50.
        max_points (int, optional): Maximum number of points to select. Defaults to 500.

    Returns:
        np.ndarray: Indices of the selected points.
    """
    threshold = np.percentile(landscape, percentile)
    indices = np.where(landscape >= threshold)[0]

    # A small candidate set (e.g. a sparse pool) cannot supply more than its size
    min_points = min(min_points, len(landscape))

    # Adjust if too few/many points
    if len(indices) < min_points:
        # Lower threshold to get more points
        indices = np.argpartition(landscape, -min_points)[-min_points:]
    elif len(indices) > max_points:
        # Take top max_points from the selected region
        top_in_region = np.argpartition(landscape[indices], -max_points)[-max_points:]
        indices = indices[top_in_region]
    
    return indices


def penalize_landscape_fast(
    landscape: np.ndarray,
    X_candidates: np.ndarray,
    X_train: np.ndarray,
    radius: float = 0.1,
    strength: float = 1.0
    ) -> np.ndarray:
    """Fast version for large candidate sets using cKDTree.

    Args:
        landscape (np.ndarray): 
        X_candidates (np.ndarray): 
        X_train (np.ndarray): 
        radius (float, optional): . Defaults to 0.1.
        strength (float, optional): . Defaults to 1.0.

    Returns:
        np.ndarray: Corrected landscape.
    """
    if X_train.shape[0] == 0:
        return landscape

    # Build KDTree for screened points
    tree = cKDTree(X_train)

    # Query nearest distance for each candidate
    min_dists, _ = tree.query(X_candidates, k=1)

    # Gaussian penalty
    penalties = np.exp(- (min_dists**2) / (2 * radius**2))
    corrected = landscape * (1 - strength * penalties)
    
    return corrected

# --------------------------------------------------------------
# Phase 2 — Multi-property scalarization utilities
# --------------------------------------------------------------

def compute_per_property_stats(
    Y_train: np.ndarray,
    target_names: list[str],
) -> dict[str, tuple[float, float]]:
    """Compute per-property (y_min, y_max) from the current training targets.

    Used by ``scalarize`` to normalize each property to [0, 1] range before
    applying the augmented Chebyshev or weighted-sum formula (DESIGN.md §D8).

    Args:
        Y_train: Training targets of shape (N, P).
        target_names: Ordered list of P property names matching ``Y_train`` columns.

    Returns:
        dict mapping each name to ``(y_min, y_max)`` floats.
    """
    assert Y_train.ndim == 2 and Y_train.shape[1] == len(target_names), (
        f"Y_train must be 2-D with {len(target_names)} columns, "
        f"got shape {Y_train.shape}."
    )
    return {
        name: (float(Y_train[:, i].min()), float(Y_train[:, i].max()))
        for i, name in enumerate(target_names)
    }


def scalarize(
    mus: np.ndarray,
    sigmas: np.ndarray,
    weights: np.ndarray,
    y_min: np.ndarray,
    y_max: np.ndarray,
    method: str = "augmented_chebyshev",
    rho: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Scalarize per-property (mu, sigma) arrays into 1-D acquisition inputs.

    **Convention:** all properties are treated as objectives to *maximise*.
    The normalisation maps each property to quality space — ``mu_tilde_i = 1``
    corresponds to the current best observed value, ``0`` to the worst.  This
    is the opposite of Knowles (2006) / ParEGO, which operates in cost space
    (0 = ideal).  Applying the Knowles negation form
    (``-max_i(w_i*(1-mu_tilde_i))``) in quality space is **not** equivalent to
    the min-formulation below for non-uniform weights, and produces different
    Pareto-front exploration.  The min-formulation is the natural Chebyshev
    max-min principle in quality space: maximise the weakest weighted property.

    The uncertainty ``sigma_z`` is propagated via the delta method under the
    independence assumption.

    Supported methods:

    * ``"augmented_chebyshev"`` (default): ::

          mu_tilde_i = (mu_i - y_min_i) / (y_max_i - y_min_i + eps)
          z = min_i(w_i * mu_tilde_i)  +  rho * sum_i(w_i * mu_tilde_i)

      Maximising ``z`` promotes Pareto-balanced candidates: the min term
      forces the weakest property to be as high as possible; the rho term
      breaks ties in favour of overall quality.

      Gradient (delta method): ``dz/dmu_i = w_i * (rho + I(i == argmin)) / denom_i``.

    * ``"weighted_sum"``: ``z = sum_i(w_i * mu_tilde_i)``.
      Gradient: ``dz/dmu_i = w_i / denom_i``.

    Args:
        mus: Mean predictions of shape (N, P).
        sigmas: Std predictions of shape (N, P).
        weights: Weight vector of shape (P,), non-negative, should sum to 1.
            For ``augmented_chebyshev`` the weights act **inversely**: the
            ``min`` term is limited by the property with the smallest
            ``w_i * mu_tilde_i``, so a larger ``w_i`` moves the choice *away*
            from property ``i`` (``[0.8, 0.2]`` favours the second property).
            Near the corners (smallest weight below ~``rho``) the ``rho`` term
            dominates and the direction flips back. Irrelevant for random
            (Dirichlet) weights, which are symmetric; relevant for a fixed
            ``weights:`` entry.
        y_min: Per-property minimum from training set, shape (P,).
        y_max: Per-property maximum from training set, shape (P,).
        method: Scalarization method — ``"augmented_chebyshev"`` or
            ``"weighted_sum"``.
        rho: Augmented Chebyshev regularization coefficient (default 0.05).

    Returns:
        ``(mu_z, sigma_z)``: 1-D arrays of length N.
    """
    eps = 1e-12
    denom = y_max - y_min + eps                                     # (P,)

    # Normalize: mu_tilde_i = (mu_i - y_min_i) / denom_i
    mu_tilde = (mus - y_min[None, :]) / denom[None, :]              # (N, P)
    w_tilde = weights[None, :] * mu_tilde                           # (N, P)

    if method == "weighted_sum":
        mu_z = np.sum(w_tilde, axis=1)                             # (N,)
        grad = weights / denom                                      # (P,)
        sigma_z = np.sqrt(np.sum((grad[None, :] * sigmas) ** 2, axis=1))

    elif method == "augmented_chebyshev":
        k_star = np.argmin(w_tilde, axis=1)                        # (N,) — weakest property
        mu_z = np.min(w_tilde, axis=1) + rho * np.sum(w_tilde, axis=1)
        # active indicator: shape (N, P)
        active = (np.arange(mus.shape[1])[None, :] == k_star[:, None]).astype(float)
        grad = weights[None, :] * (active + rho) / denom[None, :]  # (N, P)
        sigma_z = np.sqrt(np.sum((grad * sigmas) ** 2, axis=1))    # (N,)

    else:
        raise ValueError(
            f"Unknown scalarization method '{method}'. "
            "Choose 'augmented_chebyshev' or 'weighted_sum'."
        )

    return mu_z, sigma_z


class WeightSampler:
    """Sample weight vectors for ParEGO-style multi-property acquisition.

    Three modes are supported:

    * ``"dirichlet"``: draw from ``Dirichlet(alpha, ..., alpha)``.
    * ``"uniform"``: alias for Dirichlet with ``alpha=1`` (uniform on simplex).
    * ``"fixed"``: return a user-supplied constant weight vector (normalised to
      sum to 1).

    All sampling is done through a ``np.random.Generator`` so runs are
    reproducible when the generator is seeded.

    Args:
        mode: ``"dirichlet"``, ``"uniform"``, or ``"fixed"``.
        n_properties: Dimension of the weight vector.
        alpha: Dirichlet concentration parameter (used only for
            ``"dirichlet"`` mode; default 1.0 == uniform Dirichlet).
        weights: Fixed weight vector of shape ``(n_properties,)`` (required for
            ``"fixed"`` mode only).
    """

    def __init__(
        self,
        mode: str,
        n_properties: int,
        alpha: float = 1.0,
        weights: np.ndarray | None = None,
    ) -> None:
        valid_modes = ("dirichlet", "uniform", "fixed")
        if mode not in valid_modes:
            raise ValueError(
                f"Unknown WeightSampler mode '{mode}'. Choose from {valid_modes}."
            )
        if mode == "fixed":
            if weights is None:
                raise ValueError("'weights' must be provided when mode='fixed'.")
            weights = np.asarray(weights, dtype=float)
            if weights.shape != (n_properties,):
                raise ValueError(
                    f"weights must have shape ({n_properties},), got {weights.shape}."
                )
            if np.any(weights < 0):
                raise ValueError("All weights must be non-negative.")
        self.mode = mode
        self.n_properties = n_properties
        self.alpha = float(alpha)
        self._weights = weights

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """Draw a weight vector.

        Args:
            rng: NumPy random Generator (seeded externally for reproducibility).

        Returns:
            np.ndarray of shape ``(n_properties,)``, non-negative, summing to 1.
        """
        if self.mode in ("dirichlet", "uniform"):
            alpha_val = self.alpha if self.mode == "dirichlet" else 1.0
            return rng.dirichlet(np.full(self.n_properties, alpha_val))
        # mode == "fixed"
        total = self._weights.sum()
        return self._weights / total if total > 0 else self._weights.copy()

    def __repr__(self) -> str:
        if self.mode == "fixed":
            return f"WeightSampler(mode='fixed', weights={self._weights})"
        return (
            f"WeightSampler(mode='{self.mode}', n_properties={self.n_properties}"
            + (f", alpha={self.alpha}" if self.mode == "dirichlet" else "")
            + ")"
        )


# --------------------------------------------------------------
# Acquisition function implementations
# --------------------------------------------------------------

class AcquisitionFunction:
    """
    Acquisition function class.
    """
    def __init__(self, acquisition_mode: str, y_best: float, **kwargs) -> None:
        """Initialize the acquisition function.

        Args:
            acquisition_mode (str): The mode of the acquisition function.
            y_best (float): The best observed value.
        kwargs: Additional parameters for specific acquisition functions.
        """
        self.acquisition_mode = acquisition_mode
        self.modes = ['upper_confidence_bound', 
                      'uncertainty_landscape', 
                      'maximum_predicted_value',
                      'expected_improvement',
                      'target_expected_improvement',
                      'percentage_target_expected_improvement',
                      'exploration_mutual_info']
        # check for numbered modes (e.g., expected_improvement_1, expected_improvement_2, etc.)
        mode_split = acquisition_mode.split('_')
        if mode_split[-1].isdigit() and '_'.join(mode_split[:-1]) in self.modes:
            self.acquisition_mode = '_'.join(mode_split[:-1])
        else:
            assert acquisition_mode in self.modes, f'Function "{acquisition_mode}" not implemented, choose from {self.modes.keys()}'
        # additional parameters
        self.y_best = y_best
        self.y_target = kwargs.get('y_target', y_best)
        self.kappa = kwargs.get('kappa', 2.0)
        self.xi = kwargs.get('xi', 1.e-2)
        self.dist = kwargs.get('dist', None)
        self.epsilon = kwargs.get('epsilon', None)
        self.tei_percentage = kwargs.get('percentage', None)
        # multi-property dispatch (stored so internal callers like batch_highest_landscape
        # that call landscape_acquisition without explicit target args still work)
        self.target_variable = kwargs.get('target_variable', None)
        self.target_variables = kwargs.get('target_variables', None)
        # joint-entry scalarization params (P2.3)
        self.weights = kwargs.get('weights', None)
        self.scalarization = kwargs.get('scalarization', 'augmented_chebyshev')
        self.y_stats = kwargs.get('y_stats', None)
        self.rho = float(kwargs.get('rho', 0.05))
        # assertions
        if self.acquisition_mode == 'expected_improvement':
            assert self.xi >= 0, "`xi` must be non-negative."
        if self.acquisition_mode == 'target_expected_improvement':
            assert (self.dist is None) != (self.epsilon is None), "Provide exactly one of `d` (best closeness) or `epsilon` (band width)."
        if self.acquisition_mode == 'percentage_target_expected_improvement':
            assert self.tei_percentage is not None, "`percentage` must be provided for percentage_target_expected_improvement."


    def landscape_acquisition(
        self,
        X_candidates: np.ndarray,
        ml_model: MLModel | MultiPropertyMLModel,
        target_variable: str | None = None,
        target_variables: list[str] | None = None,
        weights: np.ndarray | None = None,
        scalarization: str | None = None,
        y_stats: dict | None = None,
        rho: float | None = None,
    ) -> np.ndarray:
        """Generate a 1-D acquisition landscape over the candidate points.

        Dispatch logic (first match wins):

        1. ``target_variables`` is not None → **joint branch**: scalarize across
           the listed properties via ``scalarize()``, feed ``(mu_z, sigma_z)``
           into the standard single-property formula. Requires ``weights`` and
           ``y_stats``.
        2. ``target_variable`` is not None → **per-property branch**: call
           ``ml_model.predict_property()``.
        3. Both None → **legacy path**: call ``ml_model.predict()`` directly
           (single-property ``MLModel`` backwards compat).

        For internal callers such as ``batch_highest_landscape`` that invoke
        this method with no explicit args, all dispatch parameters default to
        the values stored on the instance at construction time.

        Args:
            X_candidates (np.ndarray): Candidate points.
            ml_model: Trained model — ``MLModel`` or ``MultiPropertyMLModel``.
            target_variable (str | None): Single property name (per-property branch).
            target_variables (list[str] | None): Property names (joint branch).
            weights (np.ndarray | None): Weight vector for joint scalarization;
                overrides ``self.weights`` when not None.
            scalarization (str | None): Scalarization method for joint branch;
                overrides ``self.scalarization`` when not None.
            y_stats (dict | None): Per-property ``(y_min, y_max)`` stats;
                overrides ``self.y_stats`` when not None.
            rho (float | None): Augmented Chebyshev regularisation coefficient;
                overrides ``self.rho`` when not None.

        Returns:
            np.ndarray: 1-D acquisition landscape of length ``len(X_candidates)``.
        """
        # Explicit args take precedence over stored instance attrs.
        effective_target_variables = target_variables if target_variables is not None else self.target_variables
        effective_target_variable  = target_variable  if target_variable  is not None else self.target_variable
        effective_weights          = weights           if weights          is not None else self.weights
        effective_scalarization    = scalarization     if scalarization    is not None else self.scalarization
        effective_y_stats          = y_stats           if y_stats          is not None else self.y_stats
        effective_rho              = rho               if rho              is not None else self.rho

        if effective_target_variables is not None:
            # Joint branch: scalarize across the requested properties.
            if effective_weights is None:
                raise ValueError(
                    "weights must be provided for joint multi-property acquisition. "
                    "They are resolved by sampling_block via WeightSampler or a fixed list."
                )
            if effective_y_stats is None:
                raise ValueError(
                    "y_stats must be provided for joint multi-property acquisition. "
                    "Call compute_per_property_stats(Y_train, target_names) in sampling_block."
                )
            _, mus, sigmas = ml_model.predict(X_candidates)  # (N, P_all)
            # Slice to the declared target_variables in the declared order.
            prop_indices = [ml_model.target_names.index(t) for t in effective_target_variables]
            mus_sub    = mus[:, prop_indices]    # (N, P_sub)
            sigmas_sub = sigmas[:, prop_indices]  # (N, P_sub)
            y_min_arr = np.array([effective_y_stats[t][0] for t in effective_target_variables])
            y_max_arr = np.array([effective_y_stats[t][1] for t in effective_target_variables])
            mu, sigma = scalarize(
                mus_sub, sigmas_sub, effective_weights, y_min_arr, y_max_arr,
                method=effective_scalarization, rho=effective_rho,
            )

        elif effective_target_variable is not None:
            # Per-property branch: delegate predict to the named property.
            _, mu, sigma = ml_model.predict_property(X_candidates, effective_target_variable)
        else:
            # Legacy path: single-property MLModel, mu/sigma are 1-D.
            _, mu, sigma = ml_model.predict(X_candidates)

        if self.acquisition_mode == 'upper_confidence_bound':
            return upper_confidence_bound(mu=mu, sigma=sigma, kappa=self.kappa)

        elif self.acquisition_mode == 'uncertainty_landscape':
            return uncertainty_landscape(sigma=sigma)

        elif self.acquisition_mode == 'expected_improvement':
            return expected_improvement(mu=mu, sigma=sigma, y_best=self.y_best, xi=self.xi)

        elif self.acquisition_mode == 'target_expected_improvement':
            return target_expected_improvement(mu=mu, sigma=sigma, y_target=self.y_target, dist=self.dist, epsilon=self.epsilon)

        elif self.acquisition_mode == 'percentage_target_expected_improvement':
            return percentage_target_expected_improvement(mu=mu, sigma=sigma, y_best=self.y_best, percentage=self.tei_percentage)

        elif self.acquisition_mode == 'exploration_mutual_info':
            if effective_target_variables is not None:
                raise ValueError(
                    "exploration_mutual_info is not defined for joint multi-property "
                    "entries. Its sigma is the scalarized sigma_z, a weight-dependent "
                    "blend of the per-property uncertainties, and no single observation "
                    "noise corresponds to it — the mutual-information ratio would be "
                    "meaningless. Use a per-property entry ('target_variable') instead."
                )
            if hasattr(ml_model, 'target_names'):
                # Multi-property wrapper: the noise belongs to one property.
                # No target_variable means the legacy first-property default,
                # matching the prop_idx=0 fallback in sampling_block.
                prop = effective_target_variable or ml_model.target_names[0]
                noise_var = ml_model.noise_variance(prop)
            else:
                # Legacy path: a bare single-property MLModel.
                if not hasattr(ml_model, 'noise_variance'):
                    raise ValueError(
                        f"{ml_model!r} does not define a noise variance; "
                        "exploration_mutual_info requires a GPR with a WhiteKernel."
                    )
                noise_var = ml_model.noise_variance
            return exploration_mutual_info(sigma=sigma, noise_var=noise_var)

        elif self.acquisition_mode == 'maximum_predicted_value':
            return maximum_predicted_value(mu=mu)
        

def upper_confidence_bound(mu: np.ndarray, sigma: np.ndarray, kappa: float=2.0) -> np.ndarray:
    """Acquisition function: Upper Confidence Bound (UCB) function.

    Args:
        mu (np.ndarray): Mean predictions.
        sigma (np.ndarray): Standard deviation of the predictions.
        kappa (float, optional): Exploration-exploitation tradeoff parameter. Defaults to 2.0.

    Returns:
        np.ndarray: UCB scores.
    """
    return mu + kappa * sigma


def uncertainty_landscape(sigma: np.ndarray) -> np.ndarray:
    """Explore using the model uncertainty landscape

    Args:
        sigma (np.ndarray): Standard deviation of the predictions.

    Returns:
        np.ndarray: Uncertainty scores.
    """
    return sigma


def exploration_mutual_info(sigma: np.ndarray, noise_var: float) -> np.ndarray:
    """Score(x) = 0.5 * log(1 + sigma_f^2 / noise_var).
    `noise_var` = observational noise variance (e.g., WhiteKernel(noise_level) from sklearn GPR).

    Args:
        sigma (np.ndarray): Standard deviation of the predictions.
        noise_var (float): Observational noise variance.

    Returns:
        np.ndarray: Exploration scores.
    """
    sigma_y = np.maximum(sigma, 1e-12)
    sigma_f2 = np.maximum(sigma_y**2 - noise_var, 0.0)
    score = 0.5 * np.log1p(sigma_f2 / np.maximum(noise_var, 1e-12))
    return score


def expected_improvement(mu: np.ndarray, sigma: np.ndarray, y_best: float, xi: float = 0.01) -> np.ndarray:
    """Acquisition function: Expected Improvement (EI).

    Args:
        mu (np.ndarray): Mean predictions.
        sigma (np.ndarray): Standard deviation of the predictions.
        y_best (float): Best observed value.
        xi (float, optional): Exploration-exploitation tradeoff parameter. Defaults to 0.01.

    Returns:
        np.ndarray: EI scores.
    """
    # Avoid division by zero
    sigma = sigma.clip(min=1e-9)

    # Compute Z-score
    Z = (mu - y_best - xi) / sigma
    
    # Compute EI using the normal CDF (\Phi) and PDF (\phi)
    ei = (mu - y_best - xi) * norm.cdf(Z) + sigma * norm.pdf(Z)
    
    # Ensure non-negative values (since EI is max(0, ...))
    return np.maximum(ei, 0)


def target_expected_improvement(mu: np.ndarray, sigma: np.ndarray, y_target: float, *,
    dist: float=None,        # use this for best-closeness TEI: d = current best distance to target
    epsilon: float=None,     # use this for band TEI: epsilon = tolerance
    clip_sigma: float=1e-12
    ) -> np.ndarray:
    """Mathematically derived Targeted Expected Improvement (TEI).
    Improvement: (d - |Y - t|)_+ where d = epsilon (band TEI) OR d = best_closeness (best-TEI).

    Args:
        mu (np.ndarray): Mean predictions.
        sigma (np.ndarray): Standard deviation of the predictions.
        y_target (float): Target value t.
        epsilon (float, optional): Tolerance half-width. Defaults to None.
        dist (float, optional): Current best distance to target. Defaults to None.

    Raises:
        ValueError: If neither `d` nor `epsilon` is provided.

    Returns:
        np.ndarray: TEI scores.
    """
    if (dist is None) == (epsilon is None):
        raise ValueError("Provide exactly one of `d` (best closeness) or `epsilon` (band width).")

    d_val = float(epsilon if dist is None else dist)
    sigma = np.clip(sigma, clip_sigma, None)

    t = float(y_target)
    a = t - d_val
    b = t + d_val

    z1 = (a - mu) / sigma
    z0 = (t - mu) / sigma
    z2 = (b - mu) / sigma

    Phi = norm.cdf
    phi = norm.pdf

    dPhi1 = Phi(z0) - Phi(z1)
    dPhi2 = Phi(z2) - Phi(z0)

    tei = ( (d_val - t + mu) * dPhi1
          + (d_val + t - mu) * dPhi2
          + sigma * (phi(z1) - 2.0 * phi(z0) + phi(z2)) )

    # numerical safety
    tei = np.maximum(tei, 0.0)
    return tei


def percentage_target_expected_improvement(mu: np.ndarray, sigma: np.ndarray, y_best: float, percentage: float) -> np.ndarray:
    """Percentage Targeted Expected Improvement (TEI) acquisition function.

    Args:
        mu (np.ndarray): Mean predictions.
        sigma (np.ndarray): Standard deviation of the predictions.
        y_best (float): Best observed value.
        percentage (float): Percentage for target value adjustment.

    Returns:
        np.ndarray: TEI scores.
    """
    y_target = y_best * (1 - percentage / 100)
    return target_expected_improvement(mu, sigma, y_target, dist=abs(y_best - y_target))


def maximum_predicted_value(mu: np.ndarray) -> np.ndarray:
    """Acquisition function: Maximum Predicted Value (MPV).
    Returns a landscape that is zero everywhere except at the maximum predicted value.

    Args:
        mu (np.ndarray): Mean predictions.

    Returns:
        np.ndarray: MPV scores.
    """
    mpv = np.zeros_like(mu)
    mpv[mu.argmax()] = 1.0
    return mpv

# --------------------------------------------------------------
# Batch acquisition strategies
# --------------------------------------------------------------

def landscape_sanity_check(landscape: np.ndarray) -> np.ndarray:
    """Check and adjust the shape of the acquisition landscape.

    Enforces that the landscape reaching the batch selector is always 1-D.
    Multi-property scalarization must happen *before* this check inside
    ``landscape_acquisition``; by the time the landscape exits that method it
    must already be 1-D.

    Args:
        landscape (np.ndarray): Input landscape array.
    Returns:
        np.ndarray: Adjusted landscape array.
    """
    if len(landscape.shape) > 1 and landscape.shape[1] == 1:
        landscape = landscape.ravel()
        return landscape
    
    elif len(landscape.shape) > 1 and landscape.shape[1] > 1:
        raise ValueError("Landscape shape is multi dimensional. "
        "Expected 1D array or 2D array with single column. "
        "Multi output acquisition functions are not supported.")
    
    return landscape


class BatchSelectionStrategy:
    """
    Batch selection strategy class.
    """
    def __init__(self, strategy_mode: str, strategy_params: dict) -> None:
        """Initialize the batch selection strategy.

        Args:
            strategy_mode (str): The mode of the batch selection strategy.

        strategy_params (dict): Additional parameters for specific strategies.
        Parameters for different strategies:
            - Highest Landscape Sampling:
                - percentile (int): Percentile for highest landscape selection.
                - sampling_method (str): Sampling method ('fps', 'voronoi', 'random'). Defaults to 'fps'.
            - Constant Liar:
                - lie_type (str): Type of lie value ('max', 'min', 'mean').
                - lie_value (float): Specific lie value to use.
            - Local Penalization:
                - L (float): Lipschitz constant.
                - alpha (float): Penalization strength.
        """
        self.strategy_mode = strategy_mode
        self.modes = ['highest_landscape', 
                      'constant_liar', 
                      'kriging_believer',
                      'local_penalization']
        assert strategy_mode in self.modes, f'Function "{strategy_mode}" not implemented, choose from {self.modes}'
        # additional parameters
        self.percentile = strategy_params.get('percentile', 95)
        self.sampling_method = strategy_params.get('sampling_method', 'fps')
        self.lie_type = strategy_params.get('lie_type', 'max')
        self.lie_value = strategy_params.get('lie_value', None)
        self.L = strategy_params.get('L', 1.0)
        self.alpha = strategy_params.get('alpha', 1.0)

    def batch_acquire(
        self,
        X_candidates: np.ndarray,
        model: MLModel,
        acquisition_function: AcquisitionFunction,
        batch_size: int,
        #
        X_train: np.ndarray = None,
        y_train: np.ndarray = None
    ) -> np.ndarray:
        """Perform batch acquisition based on the selected strategy.

        Args:
            X_candidates (np.ndarray): Candidate points.
            model (MLModel): Machine learning model.
            acquisition_function (AcquisitionFunction): Acquisition function instance.
            batch_size (int): Number of points to acquire.
            X_train (np.ndarray, optional): Training input points. Defaults to None.
            y_train (np.ndarray, optional): Training target values. Defaults to None.

        Returns:
            np.ndarray: Indices of selected points.
        """
        if self.strategy_mode == 'highest_landscape':
            return batch_highest_landscape(
                X_candidates=X_candidates,
                model=model,
                acquisition_function=acquisition_function,
                batch_size=batch_size,
                percentile=self.percentile,
                sampling_method=self.sampling_method,
            )
        
        elif self.strategy_mode == 'constant_liar':
            if self.lie_value is None:
                # Determine lie value based on lie type
                if self.lie_type == 'max':
                    _, mu, _ = model.predict(X_candidates)
                    self.lie_value = np.max(mu)
                elif self.lie_type == 'min':
                    _, mu, _ = model.predict(X_candidates)
                    self.lie_value = np.min(mu)
                elif self.lie_type == 'mean':
                    _, mu, _ = model.predict(X_candidates)
                    self.lie_value = np.mean(mu)
                else:
                    raise ValueError(f'Lie type "{self.lie_type}" not recognized. Choose from "max", "min", "mean".')
                
            return batch_constant_liar(
                X_candidates=X_candidates,
                model=model,
                acquisition_function=acquisition_function,
                batch_size=batch_size,
                X_train=X_train,
                y_train=y_train,
                lie_value=self.lie_value
            )
        
        elif self.strategy_mode == 'kriging_believer':
            return batch_kriging_believer(
                X_candidates=X_candidates,
                model=model,
                acquisition_function=acquisition_function,
                batch_size=batch_size,
                X_train=X_train,
                y_train=y_train
            )
        
        elif self.strategy_mode == 'local_penalization':
            return batch_local_penalization(
                X_candidates=X_candidates,
                model=model,
                acquisition_function=acquisition_function,
                batch_size=batch_size,
                L=self.L,
                alpha=self.alpha
            )
        
    def __str__(self) -> str:
        return f'BatchSelectionStrategy(strategy_mode={self.strategy_mode})'
    
    def __repr__(self) -> str:
        return self.__str__()
    
    def get_params(self) -> dict:
        param_dict = {
            'strategy_mode': self.strategy_mode,
            'percentile': self.percentile,
            'sampling_method': self.sampling_method,
            'lie_type': self.lie_type,
            'lie_value': self.lie_value,
            'L': self.L,
            'alpha': self.alpha
        }
        if self.strategy_mode != 'highest_landscape':
            param_dict.pop('percentile')
            param_dict.pop('sampling_method')
        if self.strategy_mode != 'constant_liar':
            param_dict.pop('lie_type')
            param_dict.pop('lie_value')
        if self.strategy_mode != 'local_penalization':
            param_dict.pop('L')
            param_dict.pop('alpha')
        return param_dict
    

# Highest landscape hypersurface sampling
def batch_highest_landscape(
    X_candidates: np.ndarray,
    model: MLModel,
    acquisition_function: AcquisitionFunction,
    batch_size: int,
    #
    percentile: int,
    sampling_method: str = 'fps',
) -> np.ndarray:
    """Batch acquisition using Highest Landscape Sampling strategy.

    For ``batch_size == 1`` returns the global argmax of the acquisition
    landscape.  For ``batch_size > 1`` restricts candidates to the top
    ``percentile`` by acquisition score, then samples from that quality
    region via ``sampling_method``.  When ``sampling_method='fps'``
    (default), FPS is anchored at the in-subset argmax so the
    highest-scoring point is always included and the remaining points
    maximise spatial diversity within the quality region.

    Args:
        X_candidates (np.ndarray): Candidate points.
        model (MLModel): Machine learning model.
        acquisition_function (AcquisitionFunction): Acquisition function instance.
        batch_size (int): Number of points to acquire.
        percentile (int): Percentile threshold for the quality region (batch_size > 1 only).
        sampling_method (str): Sampling method for batch_size > 1 ('fps', 'voronoi', 'random').
            Defaults to 'fps'.
    Returns:
        np.ndarray: Indices of selected points, referred to the original candidate set.
    """
    X_candidates_tmp = X_candidates.copy()
    X_candidates_indexes = np.arange(X_candidates.shape[0])

    landscape = acquisition_function.landscape_acquisition(X_candidates_tmp, model)
    landscape = landscape_sanity_check(landscape)

    if batch_size == 1:
        return np.array([int(np.argmax(landscape))])

    # Filter to top-percentile quality region
    candidate_indices = highest_landscape_selection(landscape=landscape, percentile=percentile)
    X_candidates_selected = X_candidates_tmp[candidate_indices]
    X_candidates_selected_indices = X_candidates_indexes[candidate_indices]

    # For FPS, anchor at the in-subset argmax so the best acquisition
    # score is always the first selected point.
    kwargs = {}
    if sampling_method == 'fps':
        kwargs['start_idx'] = int(np.argmax(landscape[candidate_indices]))

    sampled_indices = sample_landscape(
        X_landscape=X_candidates_selected,
        n_points=batch_size,
        sampling_mode=sampling_method,
        **kwargs,
    )

    return X_candidates_selected_indices[sampled_indices]


# Batch acquisition using Constant Liar strategy
# faithful to the CL literature (Ginsbourger et al.)
def batch_constant_liar(
    X_candidates: np.ndarray,
    model: MLModel,
    acquisition_function: AcquisitionFunction,
    batch_size: int,
    #
    X_train: np.ndarray,
    y_train: np.ndarray,
    lie_value: float = None
) -> np.ndarray:
    """Batch acquisition using Constant Liar strategy.

    Args:
        X_candidates (np.ndarray): Candidate points.
        model (MLModel): Machine learning model.
        acquisition_function (AcquisitionFunction): Acquisition function instance.
        batch_size (int): Number of points to acquire.
        X_train (np.ndarray): Training input points.
        y_train (np.ndarray): Training target values.
        lie_value (float, optional): Lie value to use. Defaults to None.
    Returns:
        np.ndarray: Indices of selected points, referred to the original candidate set.
    """
    selected_indices = []
    
    # Make local copies to avoid modifying original data
    X_train_copy = X_train.copy()
    y_train_copy = y_train.copy()
    X_candidates_copy = X_candidates.copy()
    model_copy = model

    # Track original candidate indexes
    X_candidates_indexes = np.arange(X_candidates.shape[0])

    for _ in range(batch_size):
        # Compute landscape (the methods uses MLModel.predict that returns mu,sigma internally)
        landscape_tmp = acquisition_function.landscape_acquisition(X_candidates_copy, model_copy)
        landscape_tmp = landscape_sanity_check(landscape_tmp)

        # Select the best candidate
        best_idx = np.argmax(landscape_tmp)

        # Map back to original candidate index
        original_idx = X_candidates_indexes[best_idx]
        selected_indices.append(original_idx)

        # Determine the lie value
        if lie_value is None:
            # Use the predicted mean at the selected point as the lie value
            _, mu_best, _ = model_copy.predict(X_candidates_copy[best_idx].reshape(1, -1))
            y_lie = mu_best[0]
        else:
            y_lie = np.array([lie_value], dtype=float)

        # Update the temporary training set with the selected point and lie value
        X_train_copy = np.vstack([X_train_copy, X_candidates_copy[best_idx]])  #! shapes are (N,d) and (d,)
        y_train_copy = np.vstack([y_train_copy, y_lie])  #! shapes are (N,d) and (d,)

        # Retrain the model with the updated training set
        model_copy.train(X_train_copy, y_train_copy)
        # Remove the selected point from the candidate set
        X_candidates_copy = np.delete(X_candidates_copy, best_idx, axis=0)
        X_candidates_indexes = np.delete(X_candidates_indexes, best_idx, axis=0)

    return np.array(selected_indices)


# Batch acquisition using Kriging Believer strategy
def batch_kriging_believer(
    X_candidates: np.ndarray,
    model: MLModel,
    acquisition_function: AcquisitionFunction,
    batch_size: int,
    #
    X_train: np.ndarray,
    y_train: np.ndarray
) -> np.ndarray:
    """Batch acquisition using Kriging Believer strategy.

    Args:
        X_candidates (np.ndarray): Candidate points.
        model (MLModel): Machine learning model.
        acquisition_function (AcquisitionFunction): Acquisition function instance.
        batch_size (int): Number of points to acquire.
        X_train (np.ndarray): Training input points.
        y_train (np.ndarray): Training target values.

    Returns:
        np.ndarray: Indices of selected points, referred to the original candidate set.
    """
    sampled_new_idx = []
    
    # Make local copies to avoid modifying original data
    X_train_copy = X_train.copy()
    y_train_copy = y_train.copy()
    X_candidates_copy = X_candidates.copy()
    model_copy = model

    # Track original candidate indexes
    X_candidates_indexes = np.arange(X_candidates.shape[0])

    for _ in range(batch_size):
        # Compute landscape (the methods uses MLModel.predict that returns mu,sigma internally)
        landscape_tmp = acquisition_function.landscape_acquisition(X_candidates_copy, model_copy)
        landscape_tmp = landscape_sanity_check(landscape_tmp)

        # Select the best candidate
        sampled_hls_idx = np.argmax(landscape_tmp)
        sampled_new_idx.append(X_candidates_indexes[sampled_hls_idx])

        # Predict the value at the selected point
        _, mu_best, _ = model_copy.predict(X_candidates_copy[sampled_hls_idx].reshape(1, -1))
        y_believe = mu_best[0]

        # Update the temporary training set with the selected point and believed value
        X_train_copy = np.vstack([X_train_copy, X_candidates_copy[sampled_hls_idx]])  #! shapes are (N,d) and (d,)
        y_train_copy = np.vstack([y_train_copy, y_believe])  #! shapes are (N,d) and (d,)

        # Retrain the model with the updated training set
        model_copy.train(X_train_copy, y_train_copy)

        # Remove the selected point from the candidate set
        X_candidates_copy = np.delete(X_candidates_copy, sampled_hls_idx, axis=0)
        X_candidates_indexes = np.delete(X_candidates_indexes, sampled_hls_idx, axis=0)

    return np.array(sampled_new_idx)


# Batch acquisition using Local Penalization strategy
def batch_local_penalization(
    X_candidates: np.ndarray,
    model: MLModel,
    acquisition_function: AcquisitionFunction,
    batch_size: int,
    #
    L: float = 1.0,
    alpha: float = 1.0
) -> np.ndarray:
    """Batch acquisition using Local Penalization strategy.

    Args:
        X_candidates (np.ndarray): Candidate points.
        model (MLModel): Machine learning model.
        acquisition_function (AcquisitionFunction): Acquisition function instance.
        batch_size (int): Number of points to acquire.
        L (float, optional): Lipschitz constant. Defaults to 1.0.
        alpha (float, optional): Penalization strength. Defaults to 1.0.

    Returns:
        np.ndarray: Indices of selected points, referred to the original candidate set.
    """
    selected_indices = []
    selected_points = []

    X_candidates_copy = X_candidates.copy()
    X_candidates_indexes = np.arange(len(X_candidates))
    model_copy = model

    # Compute initial acquisition landscape
    landscape = acquisition_function.landscape_acquisition(X_candidates_copy, model_copy)
    landscape = landscape_sanity_check(landscape)

    for _ in range(batch_size):
        # Start from baseline landscape
        landscape_tmp = landscape.copy()

        # Apply penalization for each already selected point
        # Simple linear penalization based on distance and Lipschitz constant
        for xp in selected_points:
            d = np.linalg.norm(X_candidates_copy - xp, axis=1)
            R = alpha / L  # radius based on Lipschitz constant
            phi = np.minimum(1.0, d / R)  # linear decay
            landscape_tmp *= phi  # apply penalization

        # Select the best candidate from the penalized landscape
        best_idx = np.argmax(landscape_tmp)
        xp_best = X_candidates_copy[best_idx]

        original_idx = X_candidates_indexes[best_idx]
        selected_indices.append(original_idx)

        selected_points.append(xp_best)

        # Remove the selected point from the candidate set and landscape for next iteration
        X_candidates_copy = np.delete(X_candidates_copy, best_idx, axis=0)
        X_candidates_indexes = np.delete(X_candidates_indexes, best_idx, axis=0)
        landscape = np.delete(landscape, best_idx, axis=0)

    return np.array(selected_indices)