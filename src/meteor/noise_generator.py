"""
Module for generating climate noise realizations using PCA and VARX modeling.

This module implements the methodology for:
1. Temperature-dependent seasonal cycle extraction using modulated harmonic regression
        xr.DataArray or list of xr.DataArray
            Generated climate realizations. If noise_only=True, returns the
            stochastic component plus temperature-modulated harmonics (but without
            direct temperature trends) that can be added to other predictions.PCA-based spatial decomposition of anomalies
3. VARX modeling of principal components
4. Stochastic simulation of new climate realizations
5. Noise-only generation for combining with annual climate projections
"""

import os
import pickle  # nosec - Used for trusted model serialization only
import warnings

import numpy as np
import regionmask
import xarray as xr
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.api import VAR

from .geo_data_utils import find_time_dim_and_cut, global_mean
from .location_matching import match_month, residual_draws


def _shock_source(rng=None):
    """
    Resolve the random source used to draw VARX innovations.

    Passing ``None`` keeps the historical behaviour of drawing from the global
    ``numpy.random`` state, so existing ``random_seed`` usage is unchanged.
    Passing an explicit :class:`numpy.random.Generator` isolates a run from
    global state, which is what makes a golden fixture reproducible across
    processes and reimplementations.

    Parameters
    ----------
    rng : np.random.Generator, optional
        Explicit generator. When None, the legacy global state is used.

    Returns
    -------
    np.random.Generator or module
        Object exposing ``multivariate_normal``.
    """
    return np.random if rng is None else rng


def project_pcs(pcs, projection):
    """
    Collapse PCs (..., n_time, n_modes) to one location's series (..., n_time).

    ``projection`` is (n_modes,), or (12, n_modes) with seasonal scaling, in
    which case step t uses row t % 12 (step 0 is a January).
    """
    if projection.ndim == 1:
        return pcs @ projection
    months = np.arange(pcs.shape[-2]) % 12
    return np.einsum("...tk,tk->...t", pcs, projection[months])


class MeteorNoiseGenerator:
    """
    Climate noise generator using PCA and VARX modeling.

    This class implements a method to generate stochastic climate realizations
    by separating deterministic (temperature-dependent seasonal cycle) and
    stochastic (internal variability) components from monthly climate data.

    Can generate either full climate realizations or noise-only components
    that can be added to annual climate projections from METEOR.

    Attributes
    ----------
    n_modes : int
        Number of PCA modes to retain
    lag_order : int
        Lag order for VARX model
    seasonal_model : sklearn.LinearRegression
        Fitted seasonal cycle regression model
    pca : sklearn.decomposition.PCA
        Fitted PCA model for anomalies
    varx_results : statsmodels VAR results
        Fitted VARX model results
    coords : dict
        Coordinate information for spatial reconstruction
    fitted : bool
        Whether the model has been fitted
    """

    def __init__(
        self,
        n_modes=40,
        lag_order=2,
        use_exog="none",
        weight_eofs=True,
        seasonal_scaling=False,
        location_matching=False,
    ):
        """
        Initialize the noise generator.

        Parameters
        ----------
        n_modes : int, default 40
            Number of PCA modes to retain. The default of 40 (raised from 10)
            captures ~90%+ of global-mean temperature variability; lower values
            truncate the spatially coherent modes that carry the global signal
            and suppress global-mean variance (point/regional variance is far
            less sensitive to truncation).
        lag_order : int, default 2
            Lag order for VARX model
        use_exog : str, default 'none'
            Exogenous variables to use in VARX model:
            - 'none': Pure VAR with no exogenous variables (recommended).
            - 'temp_only': Use only temperature.
            - 'all': Use temperature, annual_cos, annual_sin (original behavior).

            'none' is the default because using the smoothed global temperature
            (t_glob) as an exogenous regressor absorbs the persistent
            low-frequency global variability into the deterministic forced term.
            At generation t_glob is the prescribed (smooth, internally
            invariant) trajectory, so that power is not regenerated: the noise
            becomes temporally white and annual/decadal global-mean variance
            collapses (~2.5x too small for tas). The temperature-dependent
            mean and seasonal response is already captured by the seasonal
            model, so the exog regressor is redundant as well as harmful to
            internal variability. 'temp_only'/'all' are retained for backward
            compatibility but suppress low-frequency global variability.
        weight_eofs : bool, default True
            If True, area-weight the anomaly field by sqrt(cos(latitude)) before
            fitting the EOF/PCA basis, so PCA optimizes area-weighted variance
            (consistent with the global mean) rather than raw per-gridcell
            variance. This stops dense high-latitude cells from dominating the
            leading EOFs and pushing the global-mean-carrying structure into
            trailing (truncated) modes. Set False to recover the legacy
            unweighted behavior.
        seasonal_scaling : bool, default False
            Divide each gridcell's anomalies by their standard deviation for
            that calendar month before the EOF/VAR fit, and multiply generated
            anomalies by it again, so the noise has a seasonal cycle of
            variance. Without it every month gets the year-round variance.
            Off by default: with 40 modes it brings regional seasonal-mean
            variance close to the training data, but lowers the lag-1
            autocorrelation of annual global-mean tas (about 0.45 to 0.2-0.3
            in MPI-ESM1-2-LR and CanESM5). Never use it with a pr transform.
        location_matching : bool, default False
            Match the time series of regions and points to their training
            variance, see :mod:`meteor.location_matching`. Gridded fields and
            custom region masks are not matched.
        """
        self.n_modes = n_modes
        self.lag_order = lag_order
        self.use_exog = use_exog
        self.weight_eofs = weight_eofs
        self.seasonal_scaling = seasonal_scaling
        self.location_matching = location_matching
        # (12, place, 4) from match_month: every gridcell, then matched_regions
        self.location_match = None
        self.matched_regions = []
        # (12, n_space) anomaly spread per calendar month; None = no rescaling
        self.seasonal_sd = None
        # Local coupling to a parent variable (see _fit_local_coupling)
        self.coupling_parent = None
        self.coupling_components = None
        self.coupling_scale = None
        self.training_t_glob = None
        self.training_pcs = None
        # sqrt(cos-lat) weights applied to the EOF basis (set during fit when
        # weight_eofs is True; None means the basis is in raw gridcell space).
        self.eof_weights = None
        self.seasonal_model = None
        self.pca = None
        self.varx_results = None
        self.coords = None
        self.fitted = False
        self.variable_name = None

        # Plain-array view of everything generation needs. Populated by fit(),
        # by load_model() (derived from the unpickled statsmodels/sklearn
        # objects), and directly by the portable-artifact loader -- which is
        # why the generation paths read these and never the fitted objects.
        self.varx_params = None
        self.varx_intercept = None
        self.varx_A = None  # pylint: disable=invalid-name
        self.varx_B = None  # pylint: disable=invalid-name
        self.varx_sigma_u = None
        self.seasonal_coef = None
        self.seasonal_intercept = None
        self.eof_components = None

        # In-memory cache for regional EOF projections (model-invariant)
        self._regional_eof_projections = {}

        # Diagnostic outputs (optional, set during fit)
        self.diagnostics = {}
        self.diagnostics["X_features"] = None
        self.diagnostics["t_glob"] = None
        self.diagnostics["time"] = None

        # Model performance metrics (set during fit)
        self.diagnostics["seasonal_r2"] = None
        self.diagnostics["total_variance_explained"] = None
        self.diagnostics["seasonal_coef"] = None
        self.diagnostics["seasonal_intercept"] = None
        self.diagnostics["Y_data"] = None

    def _fix_coords_to_np(self):
        """Ensure coordinates are NumPy arrays for serialization."""
        if hasattr(self.coords["lat"], "values"):
            self.coords["lat"] = self.coords["lat"].values
        if hasattr(self.coords["lon"], "values"):
            self.coords["lon"] = self.coords["lon"].values
        if not isinstance(self.coords["lat"], np.ndarray):
            raise ValueError(
                "Latitude coordinates must be NumPy arrays or xarray.DataArray"
            )
        if not isinstance(self.coords["lon"], np.ndarray):
            raise ValueError(
                "Longitude coordinates must be NumPy arrays or xarray.DataArray"
            )

    def _sync_arrays_from_fitted_objects(self):
        """
        Derive the plain-array generation state from the fitted library objects.

        Called after :meth:`fit` and after :meth:`load_model` so that pickles
        written by earlier versions -- which carry only the ``statsmodels`` and
        ``sklearn`` objects -- expose the same array interface the portable
        artifact loads directly. Extraction is lossless: ``params``, ``sigma_u``,
        ``coef_``, ``intercept_`` and ``components_`` are already float64
        NumPy arrays, so the generation paths are bit-for-bit unchanged.
        """
        if self.varx_results is not None:
            self.varx_params = np.ascontiguousarray(self.varx_results.params)
            self.varx_sigma_u = np.ascontiguousarray(self.varx_results.sigma_u)
            self._decompose_varx_params()
        if self.seasonal_model is not None:
            self.seasonal_coef = np.ascontiguousarray(self.seasonal_model.coef_)
            self.seasonal_intercept = np.ascontiguousarray(
                self.seasonal_model.intercept_
            )
            # Hand the contiguous buffer back to the estimator. Straight after a
            # fit these arrays are not C-contiguous, so ascontiguousarray copies
            # them -- and keeping both the estimator's original and our copy
            # would double the largest arrays in the model for no benefit. The
            # values are identical; only the memory order changes.
            self.seasonal_model.coef_ = self.seasonal_coef
            self.seasonal_model.intercept_ = self.seasonal_intercept
        if self.pca is not None:
            self.eof_components = np.ascontiguousarray(self.pca.components_)
            self.pca.components_ = self.eof_components

    def _decompose_varx_params(self):
        """
        Split the stacked VARX parameter matrix into named coefficient arrays.

        ``statsmodels`` stacks the fitted parameters row-wise in the order
        ``[const, exog_1..exog_k, L1.y_1..L1.y_m, L2.y_1..L2.y_m, ...]`` -- the
        exogenous rows sit immediately after the intercept, not at the end of
        the matrix. Earlier releases read the lag blocks from ``params[1:]`` and
        the exogenous block from ``params[-n_exog:]``, which silently
        interleaved the exogenous rows into the first lag matrix and picked up
        trailing lag rows as exogenous coefficients whenever ``use_exog`` was
        ``'temp_only'`` or ``'all'``. Models fitted with ``use_exog='none'``
        (the default) have no exogenous rows and were never affected.

        Sets ``varx_intercept`` (n_modes,), ``varx_A`` (lag_order, n_modes,
        n_modes), ``varx_B`` (n_modes, n_exog) or None, from ``varx_params``.
        """
        params = self.varx_params
        n_modes = self.n_modes
        n_rows = params.shape[0]
        n_exog = n_rows - 1 - self.lag_order * n_modes
        if n_exog < 0:
            raise ValueError(
                f"VARX parameter matrix has {n_rows} rows, too few for "
                f"lag_order={self.lag_order} and n_modes={n_modes}"
            )

        # Every array is stored C-contiguous. Layout is part of the contract:
        # matmul summation order depends on it, so normalizing here makes a
        # freshly fitted model, a reloaded pickle and a reloaded portable
        # artifact produce bit-for-bit identical output.
        self.varx_intercept = np.ascontiguousarray(params[0, :])
        self.varx_B = (
            np.ascontiguousarray(params[1 : 1 + n_exog, :].T) if n_exog else None
        )
        lag_start = 1 + n_exog
        self.varx_A = np.ascontiguousarray(
            np.stack(
                [
                    params[lag_start + i * n_modes : lag_start + (i + 1) * n_modes, :].T
                    for i in range(self.lag_order)
                ]
            )
        )

    def _seasonal_predict(self, X):  # pylint: disable=invalid-name
        """
        Evaluate the fitted seasonal model on a design matrix.

        Equivalent to ``sklearn.LinearRegression.predict`` -- and bitwise
        identical to it, since that method computes the same dot product --
        but driven by the stored coefficient arrays so generation does not
        require a live ``sklearn`` estimator.

        Parameters
        ----------
        X : np.ndarray
            Harmonic design matrix, shape (n_time, n_features).

        Returns
        -------
        np.ndarray
            Predicted field, shape (n_time, n_space).
        """
        return X @ self.seasonal_coef.T + self.seasonal_intercept

    def _create_harmonic_features(self, time, t_glob):
        """
        Create harmonic features for seasonal cycle modeling.

        Parameters
        ----------
        time : array-like
            Time indices (in months)
        t_glob : array-like
            Global mean temperature time series

        Returns
        -------
        np.ndarray
            Design matrix X with harmonic features and interactions
        """
        months_per_year = 12
        annual_cos = np.cos(2 * np.pi * time / months_per_year)
        annual_sin = np.sin(2 * np.pi * time / months_per_year)
        semiannual_cos = np.cos(4 * np.pi * time / months_per_year)
        semiannual_sin = np.sin(4 * np.pi * time / months_per_year)

        # Stack all features into the design matrix X
        X = np.vstack(
            [
                t_glob,
                annual_cos,
                annual_sin,
                semiannual_cos,
                semiannual_sin,
                t_glob * annual_cos,
                t_glob * annual_sin,
                t_glob * semiannual_cos,
                t_glob * semiannual_sin,
            ]
        ).T

        return X

    def _extract_exog_variables(self, X):
        """
        Extract exogenous variables from feature matrix based on use_exog setting.

        Parameters
        ----------
        X : np.ndarray
            Full feature matrix from _create_harmonic_features

        Returns
        -------
        np.ndarray or None
            Exogenous variables for VARX, or None for pure VAR
        """
        if self.use_exog == "all":
            return X[:, :3]  # t_glob, annual_cos, annual_sin
        if self.use_exog == "temp_only":
            return X[:, :1]  # Only t_glob
        if self.use_exog == "none":
            return None  # Pure VAR
        raise ValueError(
            f"Invalid use_exog value: {self.use_exog}. "
            f"Must be 'all', 'temp_only', or 'none'."
        )

    # pylint: disable=too-many-locals
    def fit(
        self,
        monthly_data,
        variable_name,
        custom_global_temp=None,
        picontrol_baseline=None,
        save_diagnostics=False,
        verbose=False,
        coupling_parent=None,
    ):
        """
        Fit the noise generator to monthly climate data.

        Parameters
        ----------
        monthly_data : xr.Dataset
            Monthly climate data with dimensions (month, lat, lon, ens)
        variable_name : str
            Name of the variable to model (e.g., 'tas', 'pr')
        custom_global_temp : array-like, optional
            Custom smoothed global mean temperature timeseries to use instead
            of computing from the data. Must have same length as monthly_data
            time dimension. If None, will compute from the variable data.
        picontrol_baseline : float or xr.DataArray, optional
            Pre-industrial control baseline to use for temperature anomalies.
            If provided, global temperature will be computed relative to this
            baseline, ensuring consistency with pattern scaling. If None,
            falls back to using first 42 years of training data as baseline.
        save_diagnostics : bool, default False
            If True, saves the X features matrix, global mean, and time arrays
            to self.diagnostics dictionary with corresponding titles,
            X_features, t_glob, and time for debugging purposes.
        verbose : bool, default False
            If True, prints variance decomposition statistics after fitting.
        coupling_parent : MeteorNoiseGenerator, optional
            Fitted model of another variable in ``monthly_data`` (e.g. tas for
            pr). This variable's anomalies are then a local, seasonally varying
            multiple of the parent's plus an independent residual, which is
            what the EOFs and VAR model. See :meth:`_fit_local_coupling`.
        """
        # Extract the variable data
        if variable_name not in monthly_data:
            raise ValueError(f"Variable '{variable_name}' not found in dataset")

        ds = monthly_data.copy()

        # Get time coordinate
        time = ds["month"].values

        # Calculate or use provided global temperature
        if custom_global_temp is not None:
            # Validate custom temperature array
            if len(custom_global_temp) != len(time):
                raise ValueError(
                    f"custom_global_temp length ({len(custom_global_temp)}) "
                    f"must match data time dimension ({len(time)})"
                )
            t_glob = np.array(custom_global_temp)

        else:
            # Calculate latitude-weighted global mean temperature
            t_globm = global_mean(ds[variable_name].mean(dim=["ens"]))

            # Check if timeseries is long enough for rolling smoothing
            rolling_window = 60  # 5 years
            if len(time) < rolling_window:
                raise ValueError(
                    f"Time series too short for noise model fitting. "
                    f"Need at least {rolling_window} months ({rolling_window / 12:.1f} years), "
                    f"but got {len(time)} months ({len(time) / 12:.1f} years). "
                    f"Consider using a longer training period or reducing the smoothing window."
                )

            # Apply baseline correction
            if picontrol_baseline is not None:
                # Use piControl baseline for consistency with pattern scaling
                if isinstance(picontrol_baseline, (int, float)):
                    baseline = picontrol_baseline
                else:
                    # Assume it's an array-like, take mean
                    baseline = float(np.mean(picontrol_baseline))
                t_globm = t_globm - baseline
                print(f"   Using piControl baseline: {baseline:.3f}")
            else:
                # Fall back to original method (first 42 years)
                t_globm = t_globm - t_globm[:500].mean()  # Remove baseline
                print("   Using first 42 years as baseline")

            # Apply smoothing
            t_glob = (
                t_globm.rolling(month=rolling_window, center=True, min_periods=1)
                .mean()
                .interpolate_na("month", method="nearest", fill_value="extrapolate")
                .values
            )

        # Create harmonic features
        X = self._create_harmonic_features(time, t_glob)
        self.training_t_glob = np.asarray(t_glob, dtype=np.float64)
        # print(t_glob)
        # print(t_globm)

        # Save diagnostic outputs if requested
        if save_diagnostics:
            self.diagnostics["X_features"] = X.copy()
            self.diagnostics["t_glob"] = t_glob.copy()
            self.diagnostics["time"] = time.copy()
            print("   📊 Diagnostic outputs saved:")
            print(f"      X_features shape: {X.shape}")
            print(f"      t_glob shape: {t_glob.shape}")
            print(f"      time shape: {time.shape}")

        # Prepare data for seasonal cycle fitting
        Y_xr = (  # pylint: disable=invalid-name
            ds[variable_name].mean(dim=["ens"]).stack(space=("lat", "lon"))
        )
        Y = Y_xr.data  # pylint: disable=invalid-name

        # Fit seasonal cycle model
        self.seasonal_model = LinearRegression(fit_intercept=True)
        # Scale the columns to order one for the fit. Global-mean pr is ~1e-6 in
        # kg m-2 s-1, and scikit-learn >= 1.9 drops columns that small.
        scale = np.abs(X).max(axis=0)
        scale[scale == 0] = 1.0
        self.seasonal_model.fit(X / scale, Y)
        self.seasonal_model.coef_ = self.seasonal_model.coef_ / scale

        # Save additional diagnostic outputs if requested
        if save_diagnostics:
            self.diagnostics["seasonal_coef"] = self.seasonal_model.coef_.copy()
            self.diagnostics["seasonal_intercept"] = (
                self.seasonal_model.intercept_.copy()
            )
            self.diagnostics["Y_data"] = Y.copy()
            print("   📊 Seasonal model diagnostics saved:")
            print(
                f"      Coefficients shape: {self.seasonal_model.coef_.shape} (gridpoints × features)"
            )
            print(f"      Intercept shape: {self.seasonal_model.intercept_.shape}")
            print(f"      Y data shape: {Y.shape} (time × gridpoints)")

        # Reconstruct seasonal cycle
        seasonal_cycle_fit = self.seasonal_model.predict(X)
        seasonal_cycle_fit_xr = xr.DataArray(
            seasonal_cycle_fit, coords=Y_xr.coords, dims=Y_xr.dims
        ).unstack("space")

        # Calculate anomalies
        if picontrol_baseline is not None:
            anomalies = (
                ds[variable_name].mean(dim=["ens"])
                - seasonal_cycle_fit_xr
                - picontrol_baseline
            )
        else:
            anomalies = ds[variable_name].mean(dim=["ens"]) - seasonal_cycle_fit_xr
        # Fit PCA to anomalies
        anomalies_stacked = anomalies.stack(space=("lat", "lon"))
        anomalies_flat = anomalies_stacked.data

        self.coupling_parent = self.coupling_components = self.coupling_scale = None
        full_anomalies, parent_anomalies = anomalies_flat, None
        if coupling_parent is not None:
            anomalies_flat, parent_anomalies = self._fit_local_coupling(
                monthly_data, anomalies_flat, time, coupling_parent
            )
        if self.seasonal_scaling:
            anomalies_flat = self._standardize_by_month(anomalies_flat, time)
        else:
            self.seasonal_sd = None

        if self.weight_eofs:
            # Area-weight the basis by sqrt(cos-lat) so PCA optimizes
            # area-weighted variance (consistent with the global mean) instead
            # of raw per-gridcell variance. cos-lat is floored to keep the
            # weights strictly positive so components can be returned to
            # physical units (see _physical_components); pole cells carry
            # ~zero weight and contribute ~zero anomaly.
            lat_per_cell = anomalies_stacked["lat"].values
            self.eof_weights = np.sqrt(
                np.clip(np.cos(np.deg2rad(lat_per_cell)), 1e-6, None)
            )
            anomalies_flat = anomalies_flat * self.eof_weights
        else:
            self.eof_weights = None

        self.pca = PCA(n_components=self.n_modes)
        pcs = self.pca.fit_transform(anomalies_flat)

        # Fit VARX model to PCs
        X_exog = self._extract_exog_variables(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_var = VAR(endog=pcs, exog=X_exog)
            self.varx_results = model_var.fit(self.lag_order)

        # Store coordinate information
        self.coords = {
            "lat": ds.coords["lat"],
            "lon": ds.coords["lon"],
            "month": ds.coords["month"],
        }
        self._fix_coords_to_np()

        # Store variable name for future reference
        self.variable_name = variable_name
        self.fitted = True

        # Expose the fitted state as plain arrays; generation reads only these.
        self._sync_arrays_from_fitted_objects()

        self.location_match = None
        if self.location_matching:
            self.training_pcs = pcs
            self._fit_location_matching(
                full_anomalies, parent_anomalies, time, coupling_parent
            )

        # Compute seasonal model R² (variance explained by
        # temperature-dependent harmonics)
        seasonal_r2 = self.seasonal_model.score(X, Y)
        pca_var_explained = self.pca.explained_variance_ratio_.sum()

        # Total variance explained = seasonal component +
        # (remaining fraction × PCA)
        total_var_explained = seasonal_r2 + (1 - seasonal_r2) * pca_var_explained

        # Store for access
        self.diagnostics["seasonal_r2"] = seasonal_r2
        self.diagnostics["total_variance_explained"] = total_var_explained

        if verbose:
            print("Noise generator fitted successfully.")
            print(f"   - PCA modes: {self.n_modes}")
            print(f"   - Seasonal model R²: {seasonal_r2:.2%}")
            print(f"   - Anomaly variance explained (PCA): {pca_var_explained:.2%}")
            print(f"   - Total variance explained: {total_var_explained:.2%}")
            print(f"   - VARX lag order: {self.lag_order}")
            if self.use_exog == "all":
                print("   - Exogenous vars: t_glob, annual_cos, annual_sin")
            elif self.use_exog == "temp_only":
                print("   - Exogenous vars: t_glob only")
            else:
                print("   - Exogenous vars: none (pure VAR)")

    # pylint: disable=too-many-locals
    def _standardize_by_month(self, anomalies_flat, time):
        """
        Divide (n_time, n_space) anomalies by their spread per calendar month.

        Sets ``self.seasonal_sd``. Anomalies are centred first, since a
        constant offset (the piControl baseline) divided by a month-dependent
        scale would look like a seasonal cycle. Cells with no variance in a
        month get a zero spread and reconstruct as zero.
        """
        anomalies_flat = np.asarray(anomalies_flat, dtype=np.float64)
        anomalies_flat = anomalies_flat - anomalies_flat.mean(axis=0)
        months = np.asarray(time).astype(int) % 12
        spread = np.stack([anomalies_flat[months == m].std(axis=0) for m in range(12)])
        # Rounding-level spreads would turn rounding noise into unit variance
        spread[spread <= 1e-10 * spread.max()] = 0.0
        self.seasonal_sd = spread
        return anomalies_flat / np.where(spread > 0, spread, np.inf)[months]

    def _fit_local_coupling(self, monthly_data, anomalies_flat, time, parent):
        """
        Fit pr'(x, t) = slope(x, month) * tas'(x, t) + residual, cell by cell.

        The slope is two harmonics in calendar month, fitted by least squares
        to the parent's anomalies (computed with the parent's own seasonal
        model). Generation applies it to the parent's EOF reconstruction, so
        the coupling is stored as the parent's components and a (12, n_space)
        scale. Returns the residual, which the EOFs and VAR then model, and
        the parent's anomalies.
        """
        if len(parent.training_t_glob) != len(time):
            raise ValueError("coupling_parent was fitted on a different time axis")
        field = monthly_data[parent.variable_name].mean(dim=["ens"])
        x_parent = parent._create_harmonic_features(  # pylint: disable=protected-access
            time, parent.training_t_glob
        )
        tas = field.stack(space=("lat", "lon")).data - parent.seasonal_model.predict(
            x_parent
        )
        tas = tas - tas.mean(axis=0)
        own = np.asarray(anomalies_flat, dtype=np.float64)
        own = own - own.mean(axis=0)
        months = np.asarray(time).astype(int) % 12
        s_tt = np.stack([(tas[months == m] ** 2).sum(0) for m in range(12)])
        s_to = np.stack(
            [(tas[months == m] * own[months == m]).sum(0) for m in range(12)]
        )
        angle = 2 * np.pi * np.arange(12) / 12
        basis = np.stack(
            [
                np.ones(12),
                np.cos(angle),
                np.sin(angle),
                np.cos(2 * angle),
                np.sin(2 * angle),
            ],
            axis=1,
        )  # (12, 5)
        normal = np.einsum("mi,mj,mx->xij", basis, basis, s_tt)
        ridge = 1e-6 * np.trace(normal, axis1=1, axis2=2)[:, None, None] + 1e-30
        coef = np.linalg.solve(
            normal + ridge * np.eye(5), (basis.T @ s_to).T[..., None]
        )
        slope = basis @ coef[..., 0].T  # (12, n_space)

        self.coupling_parent = parent.variable_name
        self.coupling_components = parent.physical_eof_components()
        parent_sd = 1.0 if parent.seasonal_sd is None else parent.seasonal_sd
        self.coupling_scale = slope * parent_sd
        return own - slope[months] * tas, tas

    def _fit_location_matching(self, anomalies, parent_anomalies, time, parent):
        """Match every gridcell, the globe and every AR6 region to training."""
        if parent is not None and parent.location_match is None:
            raise ValueError("location_matching must be on for the coupling_parent too")
        regions = regionmask.defined_regions.ar6.all
        mask = regions.mask(*np.meshgrid(self.coords["lon"], self.coords["lat"]))
        cells = {r.abbrev: (mask == r.number).values for r in regions}
        cells = {name: m for name, m in cells.items() if m.any()}
        self.matched_regions = ["global", *cells]
        weights = [self.region_weight_vector()]
        weights += [self.region_weight_vector(region_mask=m) for m in cells.values()]
        weights = np.array(weights).T
        n_space = len(weights)

        def by_month(model):
            # pylint: disable-next=protected-access
            components = model._components_by_month()
            return np.broadcast_to(components, (12,) + components.shape[-2:])

        months = np.asarray(time).astype(int) % 12
        own = by_month(self)
        parts = []
        for is_region in (False, True):

            def at(x, is_region=is_region):
                return x @ weights if is_region else x

            field = at(anomalies)
            match = []
            for m in range(12):
                of_parent = None
                if parent is not None:
                    parent_match = parent.location_match[m]
                    of_parent = (
                        at(parent_anomalies),
                        parent.training_pcs,
                        at(by_month(parent)[m]),
                        at(own[m][self.n_modes :]),
                        parent_match[n_space:] if is_region else parent_match[:n_space],
                    )
                modes = self.training_pcs, at(own[m][: self.n_modes])
                match.append(match_month(months == m, field, modes, of_parent))
            parts.append(match)
        self.location_match = np.concatenate(parts, axis=1)

    def match_location(self, projection, region="global", lat=None, lon=None):
        """
        Apply the training match to one location's projection.

        Returns the matched projection (12, n_modes), the residual's loadings
        (12, 2) on the coupling parent's draw and on this variable's own, and
        the index of the location, which its draws are keyed by.
        """
        if lat is None:
            place = self.matched_regions.index(region) - len(self.matched_regions)
            place += self.location_match.shape[1]
        else:
            place = int(np.argmax(self.region_weight_vector(lat=lat, lon=lon)))
        match = self.location_match[:, place]
        n_modes = [self.n_modes, projection.shape[-1] - self.n_modes]
        return (
            projection * np.repeat(match[:, :2], n_modes, axis=1),
            match[:, 2:],
            place,
        )

    @property
    def n_pcs(self):
        """Number of PCs per realization: a coupling adds the parent's modes."""
        if self.coupling_parent is None:
            return self.n_modes
        return self.n_modes + len(self.coupling_components)

    def _components_by_month(self):
        """
        Physical components (n_modes, n_space), or (12, n_modes, n_space).

        They vary by calendar month with seasonal scaling or a coupling. With a
        coupling, the parent's modes follow this model's own.
        """
        components = self._physical_components()
        if self.seasonal_sd is not None:
            components = components[None] * self.seasonal_sd[:, None]
        if self.coupling_parent is not None:
            parent = self.coupling_components[None] * self.coupling_scale[:, None]
            own = np.broadcast_to(components, (12,) + components.shape[-2:])
            components = np.concatenate([own, parent], axis=1)
        return components

    def reconstruct_anomalies(self, pcs):
        """Turn PCs (..., n_time, n_modes) into anomalies (..., n_time, n_space)."""
        components = self._components_by_month()
        if components.ndim == 2:
            return pcs @ components
        months = np.arange(pcs.shape[-2]) % 12
        anomalies = np.empty(pcs.shape[:-1] + components.shape[-1:])
        for m in range(12):
            anomalies[..., months == m, :] = pcs[..., months == m, :] @ components[m]
        return anomalies

    def location_projection(self, weights):
        """
        Projection of the EOFs onto spatial ``weights`` (n_space,).

        Returns (n_modes,), or (12, n_modes) with seasonal scaling or a
        coupling; apply it with :func:`project_pcs`.
        """
        return self._components_by_month() @ weights

    def generate_stochastic_pcs(
        self,
        global_temp_trajectory,
        n_realizations=1,
        random_seed=None,
        rng=None,
        parent_pcs=None,
    ):
        """
        Generate stochastic principal component time series.

        This method generates only the stochastic PC loadings, which can be
        used to reconstruct either gridded fields or regional/global means.
        This enables self-consistent ensemble generation across different
        spatial aggregations.

        Parameters
        ----------
        global_temp_trajectory : array-like
            Global temperature trajectory (used for exogenous variables in VARX model)
        n_realizations : int, default 1
            Number of realizations to generate
        random_seed : int, optional
            Random seed for reproducibility. Seeds the global ``numpy.random``
            state; ignored when ``rng`` is given.
        rng : np.random.Generator, optional
            Explicit generator to draw innovations from. Preferred over
            ``random_seed`` when reproducibility must hold across processes or
            against a non-Python reimplementation, since it does not depend on
            global state. Note that the single- and multi-realization paths
            consume draws in different shapes, so ``n_realizations=1`` and
            ``n_realizations=n`` do not produce a common prefix.
        parent_pcs : np.ndarray, optional
            For a coupled model, the parent model's PCs for the same
            realizations; they are appended after this model's own.

        Returns
        -------
        np.ndarray
            Stochastic PC time series with shape:
            - (n_time, n_modes) if n_realizations == 1
            - (n_realizations, n_time, n_modes) if n_realizations > 1

        Examples
        --------
        >>> # Generate PCs once, use for multiple outputs
        >>> pcs = model.generate_stochastic_pcs(monthly_warming, n_realizations=100)
        >>> global_means = model.generate_regional_mean_realizations(
        ...     monthly_warming, region='global', stochastic_pcs=pcs)
        >>> neu_means = model.generate_regional_mean_realizations(
        ...     monthly_warming, region='NEU', stochastic_pcs=pcs)
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before generating realizations")

        if random_seed is not None and rng is None:
            np.random.seed(random_seed)

        n_time = len(global_temp_trajectory)
        time = np.arange(n_time)

        # Create exogenous variables for VARX
        X = self._create_harmonic_features(time, global_temp_trajectory)
        X_exog = self._extract_exog_variables(X)

        # Generate stochastic PCs. Single-realization path is preserved
        # byte-identical for reproducibility with a given seed; multi-realization
        # path is vectorized across realizations to avoid the Python loop.
        if n_realizations == 1:
            pcs = self._generate_stochastic_pcs(X_exog, n_time, rng=rng)
        else:
            pcs = self._generate_stochastic_pcs_batched(
                X_exog, n_time, n_realizations, rng=rng
            )
        if self.coupling_parent is None:
            return pcs
        if parent_pcs is None:
            raise ValueError(
                f"This model is coupled to {self.coupling_parent}: pass that "
                "model's PCs for the same realizations as parent_pcs"
            )
        parent_pcs = np.reshape(parent_pcs, pcs.shape[:-1] + (-1,))
        return np.concatenate([pcs, parent_pcs], axis=-1)

    # pylint: disable=too-many-locals
    def generate_realization(
        self,
        global_temp_trajectory,
        n_realizations=1,
        random_seed=None,
        noise_only=False,
        add_base=None,
        stochastic_pcs=None,
    ):
        """
        Generate stochastic climate realizations.

        Parameters
        ----------
        global_temp_trajectory : array-like
            Global temperature trajectory to drive the seasonal cycle.
            If noise_only=True, this can be any length array (values ignored for temperature effects).
        n_realizations : int, default 1
            Number of realizations to generate
        random_seed : int, optional
            Random seed for reproducibility
        noise_only : bool, default False
            If True, generate only the stochastic noise component without direct temperature
            effects or constant terms, but preserve temperature-modulated seasonal harmonics.
            This is useful for adding to METEOR annual predictions.
        add_base : xr.DataArray, optional
            Base climatology to add to each realization. If provided, the addition is done
            efficiently in NumPy before XArray conversion, avoiding expensive XArray operations.
            Must have compatible shape with the output.
        stochastic_pcs : np.ndarray, optional
            Pre-generated stochastic PCs from :meth:`generate_stochastic_pcs`. If
            provided, these PCs are used instead of generating fresh ones, enabling
            self-consistent ensemble generation shared with regional/global means.
            Shape ``(n_time, n_modes)`` or ``(n_realizations, n_time, n_modes)``.
            When provided, ``n_realizations`` is inferred from the array.

        Returns
        -------
        xr.DataArray or list of xr.DataArray
            Generated climate realizations. If noise_only=True, returns just the
            stochastic component that can be added to other predictions.
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before generating realizations")

        if random_seed is not None and stochastic_pcs is None:
            np.random.seed(random_seed)

        # Create time coordinate (shared across all realizations)
        n_time = len(global_temp_trajectory)
        time = np.arange(n_time)

        # Precompute harmonic features (shared across all realizations)
        X = self._create_harmonic_features(time, global_temp_trajectory)
        X_exog = self._extract_exog_variables(X)

        # Precompute seasonal cycle as NumPy array (shared across all realizations)
        if noise_only:
            # For noise-only: keep seasonal harmonics AND temperature-modulated harmonics
            # but remove the direct temperature effect (intercept + t_glob term)
            seasonal_cycle = self._seasonal_predict(X)

            # Calculate what to subtract (intercept + direct temperature effect)
            intercept_effect = self.seasonal_intercept
            temp_effect = (
                self.seasonal_coef[:, 0] * global_temp_trajectory[:, np.newaxis]
            )

            # Remove intercept and direct temperature effect from seasonal cycle
            seasonal_cycle_np = (
                seasonal_cycle - intercept_effect[np.newaxis, :] - temp_effect
            )
        else:
            # Standard operation: full seasonal cycle with temperature dependence
            seasonal_cycle_np = self._seasonal_predict(X)

        # Reshape seasonal cycle once
        n_lat = len(self.coords["lat"])
        n_lon = len(self.coords["lon"])
        seasonal_cycle_reshaped = seasonal_cycle_np.reshape(n_time, n_lat, n_lon)

        # Convert base climatology to NumPy if provided (once for all realizations)
        base_clim_np = None
        if add_base is not None:
            # Handle potential ensemble dimension and squeeze it
            base_values = add_base.values
            if base_values.ndim == 4:
                # Shape is (ens, time, lat, lon) - squeeze out ensemble dimension
                base_values = base_values.squeeze()

            # Now reshape to (n_time, n_lat, n_lon)
            # If the time dimension doesn't match, select the first n_time steps
            base_values = find_time_dim_and_cut(base_values, n_time, n_lat, n_lon)
            base_clim_np = base_values.reshape(n_time, n_lat, n_lon)

        # Use pre-generated PCs if provided (self-consistent ensembles), else
        # generate a fresh stochastic component per realization.
        if stochastic_pcs is not None:
            if stochastic_pcs.ndim == 2:
                pcs_to_use = [stochastic_pcs]
            else:
                pcs_to_use = list(stochastic_pcs)
            n_realizations = len(pcs_to_use)
        else:
            pcs_to_use = None

        # Generate realizations (only stochastic component varies)
        realizations = []
        for i in range(n_realizations):
            # Generate stochastic component (this is the only unique part per realization)
            if pcs_to_use is not None:
                synthetic_pcs = pcs_to_use[i]
            else:
                synthetic_pcs = self._generate_stochastic_pcs(X_exog, n_time)

            # Reconstruct anomalies (NumPy)
            reconstructed_anomalies = self.reconstruct_anomalies(synthetic_pcs)
            reconstructed_anomalies_reshaped = reconstructed_anomalies.reshape(
                n_time, n_lat, n_lon
            )

            # Combine seasonal cycle and anomalies in NumPy (FAST!)
            realization_np = seasonal_cycle_reshaped + reconstructed_anomalies_reshaped

            # Add base climatology in NumPy if provided (FAST!)
            if base_clim_np is not None:
                realization_np = realization_np + base_clim_np

            # Convert to xarray only once at the end
            realization_xr = xr.DataArray(
                realization_np,
                coords={
                    "month": time,
                    "lat": self.coords["lat"],
                    "lon": self.coords["lon"],
                },
                dims=("month", "lat", "lon"),
            )
            realizations.append(realization_xr)

        return realizations if n_realizations > 1 else realizations[0]

    # pylint: disable=invalid-name
    def _generate_stochastic_pcs(self, X_exog, n_time, rng=None):
        """
        Generate stochastic principal components using fitted VARX model.

        This optimized implementation uses batched random generation
        (generating all random shocks at once) and manual VAR time loop
        instead of repeatedly calling statsmodels forecast() which has
        significant overhead from redundant SVD decompositions.


        Parameters
        ----------
        X_exog : np.ndarray or None
            Exogenous variables for VARX model (n_time, n_exog), or None for pure VAR
        n_time : int
            Number of time steps to generate

        Returns
        -------
        np.ndarray
            Generated principal components (n_time, n_modes)
        """
        # Named coefficient arrays (see _decompose_varx_params for the layout)
        intercept = self.varx_intercept
        A_matrices = self.varx_A
        B_matrix = self.varx_B
        residual_cov = self.varx_sigma_u

        # 🚀 KEY OPTIMIZATION: Pre-generate ALL random shocks at once
        # This eliminates 97% of the bottleneck (4,212 separate MVN calls → 1 batched call)
        mean_shock = np.zeros(self.n_modes)
        all_shocks = _shock_source(rng).multivariate_normal(
            mean_shock, residual_cov, size=n_time
        )

        # Initialize synthetic PCs with zero initial conditions
        synthetic_pcs = np.zeros((n_time, self.n_modes))
        synthetic_pcs[: self.lag_order] = 0

        # Time loop (still needed for autoregressive structure)
        # VAR equation: y_t = intercept + A₁y_{t-1} + A₂y_{t-2} + ... + B·x_t + ε_t
        for t in range(self.lag_order, n_time):
            # Start with intercept
            forecast = intercept.copy()

            # Add lag contributions: A₁y_{t-1} + A₂y_{t-2} + ...
            for lag_i in range(self.lag_order):
                y_lag = synthetic_pcs[t - lag_i - 1]
                forecast += A_matrices[lag_i] @ y_lag

            # Add exogenous contribution: B·x_t (if using exogenous variables)
            if X_exog is not None:
                forecast += B_matrix @ X_exog[t]

            # Add pre-generated random shock (no MVN call here!)
            synthetic_pcs[t] = forecast + all_shocks[t]

        return synthetic_pcs

    # pylint: disable=invalid-name
    def _generate_stochastic_pcs_batched(
        self, X_exog, n_time, n_realizations, rng=None
    ):
        """Batched VARX simulation across realizations.

        Same VAR(p) autoregression as :meth:`_generate_stochastic_pcs`, but the
        state at each timestep is carried as ``(n_realizations, n_modes)`` so
        the per-timestep operation becomes a single BLAS matmul across all
        realizations. The time loop remains serial (unavoidable for AR
        recursion) but the ``n_realizations`` axis is fully vectorized.

        Returns
        -------
        np.ndarray
            Shape ``(n_realizations, n_time, n_modes)``.
        """
        n_modes = self.n_modes

        intercept = self.varx_intercept
        # pcs @ A_i.T is A_i @ pcs for each realization row
        A_matrices_T = [A.T for A in self.varx_A]
        B_matrix = self.varx_B
        residual_cov = self.varx_sigma_u

        # Precompute per-timestep constant contribution: intercept + B x_t.
        # Shape: (n_time, n_modes). Broadcasts along the leading realization axis.
        constant_term = np.broadcast_to(intercept, (n_time, n_modes)).copy()
        if X_exog is not None:
            constant_term += X_exog @ B_matrix.T

        # All shocks for all realizations in one MVN call.
        # Shape: (n_realizations, n_time, n_modes).
        all_shocks = _shock_source(rng).multivariate_normal(
            np.zeros(n_modes), residual_cov, size=(n_realizations, n_time)
        )

        pcs = np.zeros((n_realizations, n_time, n_modes))
        for t in range(self.lag_order, n_time):
            forecast = constant_term[t] + all_shocks[:, t, :]
            for lag_i, A_T in enumerate(A_matrices_T):
                # pcs[:, t-lag-1, :] is (R, m); A_T is (m, m); result (R, m)
                forecast += pcs[:, t - lag_i - 1, :] @ A_T
            pcs[:, t, :] = forecast

        return pcs

    # TODO check if we can use the weights calculator from geo_data_utils.py
    def _compute_spatial_weights(self):
        """Compute area-weighted spatial averaging weights (cosine of latitude)."""
        return np.cos(np.deg2rad(self.coords["lat"]))

    def _find_nearest_gridpoint(self, target_lat, target_lon):
        """
        Find the nearest gridpoint to the target latitude and longitude.

        Parameters
        ----------
        target_lat : float
            Target latitude in degrees
        target_lon : float
            Target longitude in degrees (0-360 or -180 to 180)

        Returns
        -------
        tuple
            (lat_idx, lon_idx) indices of the nearest gridpoint
        """
        lats = self.coords["lat"]
        lons = self.coords["lon"]

        # Normalize longitude to 0-360 range
        target_lon = target_lon % 360
        lons_normalized = lons % 360

        # Find nearest latitude
        # print(lats)
        # print(target_lat)
        lat_idx = np.argmin(np.abs(lats - target_lat))

        # Find nearest longitude
        lon_idx = np.argmin(np.abs(lons_normalized - target_lon))

        return lat_idx, lon_idx

    def _physical_components(self):
        """
        EOF components in physical (unweighted) gridcell space.

        When the basis was fit with area weighting (``self.eof_weights`` set),
        the stored PCA components live in sqrt(cos-lat)-weighted space; dividing
        by the weights returns them to physical units so reconstructions and
        regional projections are correct. Falls back to the raw components for
        models fit with ``weight_eofs=False`` and for backward compatibility
        with pickles saved before weighting was introduced.

        Returns
        -------
        np.ndarray
            EOF components, shape (n_modes, n_space), in physical units.
        """
        if getattr(self, "eof_weights", None) is None:
            return self.eof_components
        return self.eof_components / self.eof_weights

    def physical_eof_components(self):
        """
        EOF components in physical (unweighted) gridcell space.

        Public accessor for the exporters, which need the same physical-units
        basis that the generation paths reconstruct from.

        Returns
        -------
        np.ndarray
            EOF components, shape (n_modes, n_space).
        """
        return self._physical_components()

    def _get_point_eof_values(self, lat, lon):
        """
        Get EOF values at a specific point (no averaging).

        Cached in memory since EOFs are model-invariant.

        Parameters
        ----------
        lat : float
            Latitude in degrees
        lon : float
            Longitude in degrees

        Returns
        -------
        np.ndarray
            EOF values at the point, shape (n_modes,), or (12, n_modes) for a
            model fitted with seasonal scaling.
        """
        # Create cache key
        point_id = f"point_{lat:.2f}_{lon:.2f}"
        if point_id in self._regional_eof_projections:
            return self._regional_eof_projections[point_id]

        if self.seasonal_sd is not None or self.coupling_parent is not None:
            eof_point_values = self.location_projection(
                self.region_weight_vector(lat=lat, lon=lon)
            )
            self._regional_eof_projections[point_id] = eof_point_values
            return eof_point_values

        # Find nearest gridpoint
        lat_idx, lon_idx = self._find_nearest_gridpoint(lat, lon)

        # Get EOFs reshaped to spatial grid
        n_lat = len(self.coords["lat"])
        n_lon = len(self.coords["lon"])
        eof_components = self._physical_components().reshape(self.n_modes, n_lat, n_lon)

        # Extract values at the point (no averaging needed)
        eof_point_values = eof_components[:, lat_idx, lon_idx]

        # Cache and return
        self._regional_eof_projections[point_id] = eof_point_values
        return eof_point_values

    # TODO region masking and averaging from geo_data_utils.py could be reused here?

    def region_weight_vector(
        self, region="global", region_mask=None, lat=None, lon=None
    ):
        """
        Spatial weights that reduce a gridded field to one location's series.

        Returns the linear functional applied by
        :meth:`_weighted_mean_over_region`, flattened over the stacked spatial
        axis. Because that reduction is linear and data-independent, any field
        of the form ``X @ M.T + c`` can be collapsed to a single location before
        the matrix multiply: ``mean_region(X @ M.T + c) = X @ (M.T @ w) + c @ w``.
        That identity is what lets a timeseries-only client ship nine seasonal
        coefficients per location instead of nine per gridpoint.

        Point extraction is expressed in the same form, as a one-hot vector at
        the nearest gridpoint.

        Parameters
        ----------
        region : str, default 'global'
            Region identifier: ``'global'`` or an AR6 region code. Ignored when
            ``lat``/``lon`` are given.
        region_mask : np.ndarray, optional
            Custom 2D boolean mask (n_lat, n_lon), overriding ``region``.
        lat, lon : float, optional
            Point coordinates; must be supplied together.

        Returns
        -------
        np.ndarray
            Weights summing to 1, shape (n_lat * n_lon,).

        Examples
        --------
        >>> w = model.region_weight_vector(region="NEU")  # doctest: +SKIP
        >>> seasonal_coef_neu = model.seasonal_coef.T @ w  # doctest: +SKIP
        """
        n_lat = len(self.coords["lat"])
        n_lon = len(self.coords["lon"])

        if (lat is None) != (lon is None):
            raise ValueError(
                "Both lat and lon must be provided together for point extraction"
            )
        if lat is not None:
            weights = np.zeros((n_lat, n_lon))
            lat_idx, lon_idx = self._find_nearest_gridpoint(lat, lon)
            weights[lat_idx, lon_idx] = 1.0
            return weights.reshape(-1)

        lat_weights = self._compute_spatial_weights()
        weight_grid = np.repeat(lat_weights[:, np.newaxis], n_lon, axis=1)
        if region == "global" and region_mask is None:
            return (weight_grid / (np.sum(lat_weights) * n_lon)).reshape(-1)

        if region_mask is None:
            region_mask = self._get_ar6_region_mask(region)
        masked = np.where(region_mask, weight_grid, 0.0)
        total = masked.sum()
        if total <= 0:
            raise ValueError(
                f"Region '{region}' covers no gridpoints on this model grid "
                f"({n_lat}x{n_lon}); it is too small to resolve"
            )
        return (masked / total).reshape(-1)

    def _get_regional_eof_projection(self, region, region_mask=None):
        """
        Get or compute the spatial mean projection of each EOF for a region.

        Cached in memory since EOFs are model-invariant.

        Parameters
        ----------
        region : str
            Region identifier ('global' or AR6 region code like 'NEU')
        region_mask : np.ndarray, optional
            Custom 2D boolean mask (n_lat, n_lon) for the region

        Returns
        -------
        np.ndarray
            Mean projection of each EOF mode for the region, shape (n_modes,),
            or (12, n_modes) for a model fitted with seasonal scaling.
        """
        # Check cache first
        region_id = region if region_mask is None else f"custom_{id(region_mask)}"
        if region_id in self._regional_eof_projections:
            return self._regional_eof_projections[region_id]

        # Compute EOF projections
        n_lat = len(self.coords["lat"])
        n_lon = len(self.coords["lon"])

        # Get EOFs reshaped to spatial grid (n_modes, n_lat, n_lon)
        components = self._components_by_month()
        eof_components = components.reshape(-1, n_lat, n_lon)
        if region_mask is None and region != "global":
            region_mask = self._get_ar6_region_mask(region)

        eof_projections = self._weighted_mean_over_region(
            eof_components, None, None, region_mask, region
        )
        eof_projections = eof_projections.reshape(components.shape[:-1])

        # Cache and return
        self._regional_eof_projections[region_id] = eof_projections
        return eof_projections

    def generate_regional_mean_realizations(
        self,
        global_temp_trajectory,
        region="global",
        region_mask=None,
        lat=None,
        lon=None,
        n_realizations=1,
        random_seed=None,
        noise_only=False,
        add_base=None,
        stochastic_pcs=None,
        return_numpy=False,
        residual_seed=None,
        residual=True,
    ):
        """
        Generate regional/global mean or point-scale realizations efficiently.

        This method avoids creating full 3D gridded fields by computing the
        output directly from the PC projections. This is orders of magnitude
        faster when only scalar time series are needed.

        Parameters
        ----------
        global_temp_trajectory : array-like
            Global temperature trajectory to drive the seasonal cycle
        region : str, default 'global'
            Region identifier: 'global' or AR6 region code (e.g., 'NEU', 'WNA').
            Ignored if lat/lon are provided.
        region_mask : np.ndarray, optional
            Custom 2D boolean mask (n_lat, n_lon) for region. If provided, overrides `region`.
            Ignored if lat/lon are provided.
        lat : float, optional
            Latitude for point extraction (degrees). If provided with `lon`, extracts
            time series at the nearest gridpoint instead of computing regional mean.
        lon : float, optional
            Longitude for point extraction (degrees, 0-360 or -180 to 180).
            Must be provided together with `lat`.
        n_realizations : int, default 1
            Number of realizations to generate
        random_seed : int, optional
            Random seed for reproducibility
        noise_only : bool, default False
            If True, generate only stochastic component (for adding to predictions)
        add_base : xr.DataArray or np.ndarray, optional
            Base climatology to add. Can be:
            - Scalar time series (n_time,) - will be added directly
            - Gridded field (n_time, n_lat, n_lon) - will be spatially averaged/extracted at point
        stochastic_pcs : np.ndarray, optional
            Pre-generated stochastic PCs from generate_stochastic_pcs().
            If provided, these PCs are used (enabling self-consistent multi-region generation).
            Shape: (n_time, n_modes) or (n_realizations, n_time, n_modes)
        return_numpy : bool, default False
            If True, return numpy arrays. If False, return xarray DataArrays.
        residual_seed : int, optional
            For a model with ``location_matching``: seed of the random residual.
            Coupled variables must be given the same one. By default drawn from
            NumPy's global state.
        residual : bool, default True
            Whether to add that residual. False with zero ``stochastic_pcs``
            gives the forced part alone.

        Returns
        -------
        xr.DataArray or np.ndarray
            Regional/global mean or point-scale time series.

            - If n_realizations == 1:
              Shape (n_time,) with dims ('month',)
            - If n_realizations > 1:
              Shape (n_realizations, n_time) with dims ('realization', 'month')

            When return_numpy=False (default), returns xarray DataArray with proper
            coordinates and dims. When return_numpy=True, returns numpy array.

        Examples
        --------
        >>> # Fast generation of 100 global mean realizations
        >>> global_means = model.generate_regional_mean_realizations(
        ...     monthly_warming, region='global', n_realizations=100)
        >>> # Returns shape (100, n_time) with dims ('realization', 'month')
        >>>
        >>> # Point-scale generation (e.g., New York City: 40.7°N, 74°W = 286°E)
        >>> nyc_temps = model.generate_regional_mean_realizations(
        ...     monthly_warming, lat=40.7, lon=286, n_realizations=100)
        >>>
        >>> # Self-consistent multi-location generation
        >>> pcs = model.generate_stochastic_pcs(monthly_warming, n_realizations=50)
        >>> global_m = model.generate_regional_mean_realizations(
        ...     monthly_warming, region='global', stochastic_pcs=pcs)
        >>> london = model.generate_regional_mean_realizations(
        ...     monthly_warming, lat=51.5, lon=0, stochastic_pcs=pcs)
        >>> # Global mean and London share the same stochastic variability
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before generating realizations")

        # Validate lat/lon parameters
        if (lat is None) != (lon is None):
            raise ValueError(
                "Both lat and lon must be provided together for point extraction"
            )

        if random_seed is not None and stochastic_pcs is None:
            np.random.seed(random_seed)

        n_time = len(global_temp_trajectory)
        time = np.arange(n_time)
        custom_mask = lat is None and region_mask is not None

        # Get EOF projections/values (cached)
        if lat is not None and lon is not None:
            # Point extraction mode
            eof_projections = self._get_point_eof_values(lat, lon)
            location_type = "point"
            location_id = f"{lat:.2f}N_{lon:.2f}E"
        else:
            # Regional mean mode
            eof_projections = self._get_regional_eof_projection(region, region_mask)
            location_type = "region"
            location_id = region

        # Compute seasonal cycle regional mean
        X = self._create_harmonic_features(time, global_temp_trajectory)

        if noise_only:
            # For noise-only: seasonal harmonics without direct temperature effect
            seasonal_cycle = self._seasonal_predict(X)
            intercept_effect = self.seasonal_intercept
            temp_effect = (
                self.seasonal_coef[:, 0] * global_temp_trajectory[:, np.newaxis]
            )
            seasonal_cycle_full = (
                seasonal_cycle - intercept_effect[np.newaxis, :] - temp_effect
            )
        else:
            seasonal_cycle_full = self._seasonal_predict(X)

        # Compute seasonal mean (point extraction or regional average)
        n_lat = len(self.coords["lat"])
        n_lon = len(self.coords["lon"])
        seasonal_cycle_grid = seasonal_cycle_full.reshape(n_time, n_lat, n_lon)

        if lat is None and lon is None and region != "global" and region_mask is None:
            # Get mask from AR6 regions
            region_mask = self._get_ar6_region_mask(region)

        seasonal_mean = self._weighted_mean_over_region(
            seasonal_cycle_grid, lat, lon, region_mask, region
        )
        # Compute base climatology (if provided)
        base_mean = None
        if add_base is not None:
            if isinstance(add_base, xr.DataArray):
                add_base = add_base.values

            if add_base.ndim == 1:
                # Already a time series
                base_mean = add_base
            elif add_base.ndim == 3:
                # Gridded field - extract point or compute regional mean
                base_mean = self._weighted_mean_over_region(
                    add_base, lat, lon, region_mask, region
                )

        # Generate or use provided stochastic PCs
        if stochastic_pcs is None:
            X_exog = self._extract_exog_variables(X)
            if n_realizations == 1:
                pcs_to_use = [self._generate_stochastic_pcs(X_exog, n_time)]
            else:
                pcs_to_use = [
                    self._generate_stochastic_pcs(X_exog, n_time)
                    for _ in range(n_realizations)
                ]
        else:
            # Use provided PCs
            if stochastic_pcs.ndim == 2:
                # Single realization
                pcs_to_use = [stochastic_pcs]
            else:
                # Multiple realizations
                pcs_to_use = list(stochastic_pcs)

        residuals = np.zeros(len(pcs_to_use))
        if self.location_match is not None and residual and not custom_mask:
            if residual_seed is None:
                if self.coupling_parent is not None:
                    raise ValueError(
                        f"pass the residual_seed used for {self.coupling_parent}"
                    )
                residual_seed = np.random.randint(2**31)
            eof_projections, loadings, place = self.match_location(
                eof_projections, region, lat, lon
            )
            shape = (len(pcs_to_use), n_time)
            residuals = np.zeros(shape)
            for k, name in enumerate((self.coupling_parent, self.variable_name)):
                if name is not None:
                    residuals += loadings[time % 12, k] * residual_draws(
                        residual_seed, name, place, shape
                    )

        # Reconstruct regional means from PCs
        realizations = []
        for pcs, extra in zip(pcs_to_use, residuals):
            # Anomaly contribution: PCs @ EOF_projections
            anomaly_mean = project_pcs(pcs, eof_projections) + extra  # (n_time,)

            # Combine components
            realization = seasonal_mean + anomaly_mean
            if base_mean is not None:
                realization = realization + base_mean

            realizations.append(realization)

        # Return format numpy array
        if return_numpy:
            # Return as numpy array with shape (n_realizations, n_time) or (n_time,) if single
            if len(realizations) == 1:
                return realizations[0]
            return np.array(realizations)

        # Else xarray dataset or dataArray, so build attributes
        attrs = {location_type: location_id}
        if lat is not None and lon is not None:
            attrs["latitude"] = lat
            attrs["longitude"] = lon

        # Return as xarray DataArray
        if len(realizations) == 1:
            # Single realization - return 1D DataArray
            return xr.DataArray(
                realizations[0],
                coords={"month": time},
                dims=("month",),
                attrs=attrs,
            )
        # Multiple realizations - concatenate with 'realization' dimension
        return xr.DataArray(
            np.array(realizations),
            coords={
                "realization": np.arange(len(realizations)),
                "month": time,
            },
            dims=("realization", "month"),
            attrs=attrs,
        )

    def _weighted_mean_over_region(self, data, lat, lon, region_mask, region):
        """
        Compute weighted mean over a region or point extraction.

        Parameters
        ----------
        data : np.ndarray
            Input data with shape (n_time, n_lat, n_lon)
        lat : float, optional
            Latitude for point extraction (degrees)
        lon : float, optional
            Longitude for point extraction (degrees)
        region_mask : np.ndarray, optional
            Custom 2D boolean mask (n_lat, n_lon) for region
        Returns
        -------
        np.ndarray
            Weighted mean time series with shape (n_time,)
        """
        # Point extraction
        if lat is not None and lon is not None:
            lat_idx, lon_idx = self._find_nearest_gridpoint(lat, lon)
            return data[:, lat_idx, lon_idx]

        # Regional or global mean, start by computing area weights
        weights = self._compute_spatial_weights()
        weight_grid = weights[:, np.newaxis]
        if region == "global" and region_mask is None:
            # Global mean
            total_weight = np.sum(weights) * data.shape[2]
            return np.array(
                [
                    np.sum(data[t] * weight_grid) / total_weight
                    for t in range(data.shape[0])
                ]
            )
        # Regional mean
        mean_values = np.zeros(data.shape[0])
        for t in range(data.shape[0]):
            masked_data = np.where(region_mask, data[t], np.nan)
            masked_weights = np.where(region_mask, weight_grid, 0)
            mean_values[t] = np.nansum(masked_data * masked_weights) / np.sum(
                masked_weights
            )
        return mean_values

    def _get_ar6_region_mask(self, region):
        """
        Get AR6 region mask for the model grid.

        Parameters
        ----------
        region : str
            AR6 region code (e.g., 'NEU', 'WNA')

        Returns
        -------
        np.ndarray
            2D boolean mask (n_lat, n_lon) for the region
        """
        ar6_regions = regionmask.defined_regions.ar6.all

        # Find region number
        region_number = None
        for r in ar6_regions:
            if r.abbrev == region:
                region_number = r.number
                break

        if region_number is None:
            raise ValueError(f"AR6 region '{region}' not found")

        # Create mask on this grid
        lons = self.coords["lon"]

        lats = self.coords["lat"]

        lon_2d, lat_2d = np.meshgrid(lons, lats)
        mask_3d = ar6_regions.mask(lon_2d, lat_2d)
        region_mask = mask_3d == region_number
        return region_mask

    def save_model(self, filepath):
        """
        Save the fitted noise model to disk.

        Parameters
        ----------
        filepath : str
            Path to save the model
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before saving")

        model_data = {
            "n_modes": self.n_modes,
            "lag_order": self.lag_order,
            "use_exog": self.use_exog,
            "weight_eofs": self.weight_eofs,
            "eof_weights": self.eof_weights,
            "seasonal_scaling": self.seasonal_scaling,
            "seasonal_sd": self.seasonal_sd,
            "coupling_parent": self.coupling_parent,
            "coupling_components": self.coupling_components,
            "coupling_scale": self.coupling_scale,
            "training_t_glob": self.training_t_glob,
            "location_matching": self.location_matching,
            "location_match": self.location_match,
            "matched_regions": self.matched_regions,
            "training_pcs": self.training_pcs,
            "seasonal_model": self.seasonal_model,
            "pca": self.pca,
            "varx_results": self.varx_results,
            "coords": self.coords,
            "fitted": self.fitted,
            "variable_name": self.variable_name,
        }

        with open(filepath, "wb") as f:
            pickle.dump(model_data, f)

        print(f"Model saved to {filepath}")

    def load_model(self, filepath):
        """
        Load a fitted noise model from disk.

        Parameters
        ----------
        filepath : str
            Path to the saved model
        """
        with open(filepath, "rb") as f:
            model_data = pickle.load(f)  # nosec - Loading trusted model files only

        self.n_modes = model_data["n_modes"]
        self.lag_order = model_data["lag_order"]
        self.use_exog = model_data.get(
            "use_exog", "all"
        )  # Default to 'all' for backward compatibility
        # Backward compatibility: pickles predating area weighting have neither
        # key, which correctly restores the legacy unweighted behavior.
        self.weight_eofs = model_data.get("weight_eofs", False)
        self.eof_weights = model_data.get("eof_weights", None)
        self.seasonal_scaling = model_data.get("seasonal_scaling", False)
        self.seasonal_sd = model_data.get("seasonal_sd", None)
        self.coupling_parent = model_data.get("coupling_parent")
        self.coupling_components = model_data.get("coupling_components")
        self.coupling_scale = model_data.get("coupling_scale")
        self.training_t_glob = model_data.get("training_t_glob")
        self.location_matching = model_data.get("location_matching", False)
        self.location_match = model_data.get("location_match")
        self.matched_regions = model_data.get("matched_regions", [])
        self.training_pcs = model_data.get("training_pcs")
        self._regional_eof_projections = {}
        self.seasonal_model = model_data["seasonal_model"]
        self.pca = model_data["pca"]
        self.varx_results = model_data["varx_results"]
        self.coords = model_data["coords"]
        self.fitted = model_data["fitted"]
        self._fix_coords_to_np()
        # Load variable_name if available (for backward compatibility)
        self.variable_name = model_data.get("variable_name", None)

        # Derive the plain-array generation state from the unpickled objects so
        # legacy pickles and portable artifacts drive identical code paths.
        self._sync_arrays_from_fitted_objects()

        print(f"Model loaded from {filepath}")


def train_noise_model_from_cmip6(
    data_getter,
    experiments,
    model_name,
    variable_name,
    n_modes=40,
    lag_order=2,
    cache_dir=None,
    custom_global_temp=None,
    use_picontrol_baseline=True,
    save_diagnostics=False,
    use_exog="none",
    weight_eofs=True,
    verbose=False,
    baseline_experiment="piControl",
    cache_filename_prefix="",
    seasonal_scaling=False,
    coupling_parent=None,
    location_matching=False,
):
    """
    Train a noise generator from CMIP6 data.

    This is the primary training interface that provides intuitive access
    to noise model training from CMIP6 composite experimental data.

    Parameters
    ----------
    data_getter : Cmip6MeteorDataGetter
        Data getter instance with access to CMIP6 data
    experiments : list
        List of experiments to use for training (e.g., ["historical", "ssp245"])
    model_name : str
        Name of the climate model (must be available in data_getter)
    variable_name : str
        Variable to model (e.g., 'tas', 'pr')
    n_modes : int, default 40
        Number of PCA modes to retain
    lag_order : int, default 2
        Lag order for VARX model
    cache_dir : str, optional
        Directory to cache the trained model. If None, model is not cached.
    custom_global_temp : array-like, optional
        Custom smoothed global mean temperature timeseries to use for training
        instead of computing from the variable data. Must have same length as
        the monthly data time dimension. Useful when you want to use a specific
        temperature trajectory (e.g., from a different variable or processing).
    use_picontrol_baseline : bool, default True
        Whether to use piControl data as baseline for temperature anomalies.
        This ensures consistency with pattern scaling.
        If False, falls back to using first 42 years of training data.
    save_diagnostics : bool, default False
        If True, saves diagnostic outputs (X features matrix, global mean, time)
        to the fitted model for debugging purposes. Access via
        model.diagnostic_X_features, model.diagnostic_t_glob, model.diagnostic_time,
        model.diagnostic_seasonal_coef, model.diagnostic_seasonal_intercept,
        and model.diagnostic_Y_data.
    use_exog : str, default 'none'
        Exogenous variables to use in VARX model:
        - 'none': Pure VAR with no exogenous variables (recommended; preserves
          low-frequency global variability)
        - 'temp_only': Use only temperature
        - 'all': Use temperature, annual_cos, annual_sin (may cause spurious seasonality)
        See MeteorNoiseGenerator for why t_glob as an exog regressor suppresses
        global-mean internal variability.
    weight_eofs : bool, default True
        If True, area-weight the anomaly field by sqrt(cos(latitude)) before
        fitting the EOF basis so global-mean variability is preserved. See
        MeteorNoiseGenerator for details. Set False for legacy unweighted EOFs.
    verbose : bool, default False
        If True, prints variance decomposition statistics after fitting.
    seasonal_scaling : bool, default False
        Per-gridcell, per-calendar-month rescaling. See MeteorNoiseGenerator.
    coupling_parent : MeteorNoiseGenerator, optional
        Fitted model of a variable to couple this one to. See
        MeteorNoiseGenerator.fit.
    location_matching : bool, default False
        Match regions and points to training. See MeteorNoiseGenerator.

    Returns
    -------
    MeteorNoiseGenerator
        Fitted noise generator ready for realization generation

    Examples
    --------
    >>> # Train a temperature noise model with piControl baseline
    >>> noise_model = train_noise_model_from_cmip6(
    ...     data_getter, ["historical", "ssp245"], "CanESM5", "tas",
    ...     n_modes=8, cache_dir="./models"
    ... )
    >>>
    >>> # Generate realizations
    >>> realizations = noise_model.generate_realization(temp_trajectory)
    """
    # Get monthly training data
    monthly_data = data_getter.make_meteor_training_data_composite(
        experiments, model_name, monthly=True
    )

    # Get piControl baseline if requested
    picontrol_baseline = None
    if use_picontrol_baseline:
        try:
            # Try to fetch piControl data for baseline calculation
            picontrol_data = data_getter.get_single_var_mod_data_yearmean(
                baseline_experiment, variable_name, model_name
            )
            picontrol_baseline = float(picontrol_data.mean().values)
            print(
                f"   Fetched {baseline_experiment} baseline for {model_name} "
                f"{variable_name}: {picontrol_baseline:.3f}"
            )
        except (KeyError, AttributeError) as e:
            print(
                f"   Warning: Could not fetch piControl data ({e}), falling back to legacy baseline"
            )
            picontrol_baseline = None

    # Create and fit noise generator
    noise_gen = MeteorNoiseGenerator(
        n_modes=n_modes,
        lag_order=lag_order,
        use_exog=use_exog,
        weight_eofs=weight_eofs,
        seasonal_scaling=seasonal_scaling,
        location_matching=location_matching,
    )
    noise_gen.fit(
        monthly_data,
        variable_name,
        custom_global_temp=custom_global_temp,
        picontrol_baseline=picontrol_baseline,
        save_diagnostics=save_diagnostics,
        verbose=verbose,
        coupling_parent=coupling_parent,
    )
    # Cache if requested
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(
            cache_dir,
            f"{cache_filename_prefix}{model_name}_{variable_name}_noise_model.pkl",
        )
        noise_gen.save_model(cache_path)

    return noise_gen


def train_multiple_noise_models_from_cmip6(
    data_getter,
    experiments,
    models=None,
    variables=None,
    n_modes=40,
    lag_order=2,
    cache_dir=None,
    custom_global_temp=None,
    use_picontrol_baseline=True,
    use_exog="none",
    weight_eofs=True,
):
    """
    Train noise generators for multiple model/variable combinations.

    This method provides batch training functionality for multiple
    models and variables, useful for comprehensive noise model creation.

    Parameters
    ----------
    data_getter : Cmip6MeteorDataGetter
        Data getter instance with access to CMIP6 data
    experiments : list
        List of experiments to use for training
    models : list, optional
        List of models to train. If None, uses all available models.
    variables : list, optional
        List of variables to train. If None, uses all fields in data getter.
    n_modes : int, default 40
        Number of PCA modes to retain
    lag_order : int, default 2
        Lag order for VARX model
    cache_dir : str, optional
        Directory to cache trained models
    custom_global_temp : array-like, optional
        Custom smoothed global mean temperature timeseries to use for all
        model/variable combinations. Must have same length as monthly data.
    use_picontrol_baseline : bool, default True
        Whether to use piControl data as baseline for temperature anomalies.
        This ensures consistency with pattern scaling.
        If False, falls back to using first 42 years of training data.
    use_exog : str, default 'none'
        Exogenous variables to use in VARX model:
        - 'none': Pure VAR with no exogenous variables (recommended; preserves
          low-frequency global variability)
        - 'temp_only': Use only temperature
        - 'all': Use temperature, annual_cos, annual_sin (may cause spurious seasonality)
        See MeteorNoiseGenerator for why t_glob as an exog regressor suppresses
        global-mean internal variability.
    weight_eofs : bool, default True
        If True, area-weight the anomaly field by sqrt(cos(latitude)) before
        fitting the EOF basis so global-mean variability is preserved. See
        MeteorNoiseGenerator for details. Set False for legacy unweighted EOFs.

    Returns
    -------
    dict
        Dictionary mapping (model, variable) tuples to fitted noise generators.
        Nested dictionary with structure: {model: {variable: MeteorNoiseGenerator}}

    Examples
    --------
    >>> # Train noise models for all available combinations with piControl baseline
    >>> noise_models = train_multiple_noise_models_from_cmip6(
    ...     data_getter, ["historical", "ssp245"],
    ...     models=["CanESM5", "CESM2"], variables=["tas", "pr"],
    ...     cache_dir="./models"
    ... )
    >>>
    >>> # Access specific model
    >>> tas_model = noise_models["CanESM5"]["tas"]
    """
    if models is None:
        models = data_getter.models
    if variables is None:
        variables = data_getter.flds

    noise_models = {}

    for model in models:
        if not data_getter.check_if_model_has_data(model):
            print(f"Skipping {model} - no complete data available")
            continue

        noise_models[model] = {}

        for variable in variables:
            print(f"Training noise model for {model} - {variable}")
            try:
                noise_gen = train_noise_model_from_cmip6(
                    data_getter,
                    experiments,
                    model,
                    variable,
                    n_modes=n_modes,
                    lag_order=lag_order,
                    cache_dir=cache_dir,
                    custom_global_temp=custom_global_temp,
                    use_picontrol_baseline=use_picontrol_baseline,
                    use_exog=use_exog,
                    weight_eofs=weight_eofs,
                )
                noise_models[model][variable] = noise_gen
            except Exception as e:  # pylint: disable=broad-exception-caught
                print(f"Failed to train noise model for {model} - {variable}: {e}")
                continue

    return noise_models


def load_noise_model_from_cache(cache_dir, model_name, variable_name):
    """
    Load a previously cached noise model.

    Parameters
    ----------
    cache_dir : str
        Directory containing cached models
    model_name : str
        Name of the climate model
    variable_name : str
        Name of the variable

    Returns
    -------
    MeteorNoiseGenerator
        Loaded noise generator

    Examples
    --------
    >>> # Load a previously trained model
    >>> noise_model = load_noise_model_from_cache(
    ...     "./models", "CanESM5", "tas"
    ... )
    """
    cache_path = os.path.join(
        cache_dir, f"{model_name}_{variable_name}_noise_model.pkl"
    )

    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"No cached model found at {cache_path}")

    noise_gen = MeteorNoiseGenerator()
    noise_gen.load_model(cache_path)
    return noise_gen


def validate_noise_model_cache(  # pylint: disable=too-many-return-statements
    cache_file,
    variable_name,
    n_modes=40,
    lag_order=2,
    use_exog=None,
    weight_eofs=None,
    seasonal_scaling=None,
):
    """
    Validate a cached noise model file.

    Checks if the cached pickle file exists, can be loaded, and contains
    the expected configuration (n_modes, lag_order, variable_name, and
    optionally use_exog and weight_eofs) and required attributes
    (pca, varx_results).

    ``use_exog`` and ``weight_eofs`` change what the fitted model *is*, not
    just how big it is, so a cache trained under different settings is not
    interchangeable with one trained under the current configuration. They are
    opt-in (``None`` skips the check) so that callers which do not track those
    settings keep their existing behaviour.

    Parameters
    ----------
    cache_file : str
        Path to the cached noise model file
    variable_name : str
        Expected variable name (e.g., 'tas', 'pr')
    n_modes : int, optional
        Expected number of PCA modes. Default is 40.
    lag_order : int, optional
        Expected temporal lag order. Default is 2.
    use_exog : str, optional
        Expected exogenous-variable setting ('none', 'temp_only', 'all').
        When None (default) the setting is not checked. Note that pickles
        written before the setting existed load as 'all'.
    weight_eofs : bool, optional
        Expected EOF area-weighting flag. When None (default) the flag is not
        checked. Pickles written before weighting existed load as False.
    seasonal_scaling : bool, optional
        Expected seasonal-scaling flag. When None (default) the flag is not
        checked. Pickles written before the option existed load as False.

    Returns
    -------
    tuple
        (is_valid, cached_model, info_dict) where:
        - is_valid: bool indicating if cache is valid
        - cached_model: loaded MeteorNoiseGenerator if valid, None otherwise
        - info_dict: dict with 'message', 'expected', 'found' information

    Examples
    --------
    >>> data_getter = Cmip6MeteorDataGetter(exps=["piControl"], flds=["tas"])
    >>> cache_file = data_getter.get_noise_model_cache_path("CESM2", "tas")
    >>> is_valid, model, info = data_getter.validate_noise_model_cache(
    ...     cache_file, "tas", n_modes=40, lag_order=2
    ... )
    >>> if is_valid:
    ...     print(f"✅ {info['message']}")
    """
    info = {
        "expected": {
            "variable_name": variable_name,
            "n_modes": n_modes,
            "lag_order": lag_order,
            "use_exog": use_exog,
            "weight_eofs": weight_eofs,
            "seasonal_scaling": seasonal_scaling,
        },
        "found": {},
        "message": "",
    }

    # Check if file exists
    if not os.path.exists(cache_file):
        info["message"] = f"Cache file not found: {cache_file}"
        return False, None, info

    # Try to load and validate
    try:
        noise_model = MeteorNoiseGenerator(n_modes=n_modes, lag_order=lag_order)
        noise_model.load_model(cache_file)

        # Extract found information
        info["found"]["n_modes"] = getattr(noise_model, "n_modes", None)
        info["found"]["lag_order"] = getattr(noise_model, "lag_order", None)
        info["found"]["variable_name"] = getattr(noise_model, "variable_name", None)
        info["found"]["use_exog"] = getattr(noise_model, "use_exog", None)
        info["found"]["weight_eofs"] = getattr(noise_model, "weight_eofs", None)
        info["found"]["seasonal_scaling"] = getattr(
            noise_model, "seasonal_scaling", False
        )

        # Validate n_modes
        if not hasattr(noise_model, "n_modes") or noise_model.n_modes != n_modes:
            info["message"] = (
                f"n_modes mismatch: expected {n_modes}, "
                f"found {info['found']['n_modes']}"
            )
            return False, None, info

        # Validate lag_order
        if not hasattr(noise_model, "lag_order") or noise_model.lag_order != lag_order:
            info["message"] = (
                f"lag_order mismatch: expected {lag_order}, "
                f"found {info['found']['lag_order']}"
            )
            return False, None, info

        # Validate variable_name
        if (
            not hasattr(noise_model, "variable_name")
            or noise_model.variable_name != variable_name
        ):
            info["message"] = (
                f"variable_name mismatch: expected '{variable_name}', "
                f"found '{info['found']['variable_name']}'"
            )
            return False, None, info

        # Validate use_exog (opt-in): a model fitted with exogenous regressors
        # is a different model, not a differently sized one.
        if use_exog is not None and info["found"]["use_exog"] != use_exog:
            info["message"] = (
                f"use_exog mismatch: expected '{use_exog}', "
                f"found '{info['found']['use_exog']}'"
            )
            return False, None, info

        # Validate weight_eofs (opt-in): the EOF basis differs between the
        # weighted and unweighted fits, so the two are not interchangeable.
        if weight_eofs is not None and bool(info["found"]["weight_eofs"]) != bool(
            weight_eofs
        ):
            info["message"] = (
                f"weight_eofs mismatch: expected {weight_eofs}, "
                f"found {info['found']['weight_eofs']}"
            )
            return False, None, info

        found = bool(info["found"]["seasonal_scaling"])
        if seasonal_scaling is not None and found != bool(seasonal_scaling):
            info["message"] = (
                f"seasonal_scaling mismatch: expected {seasonal_scaling}, "
                f"found {info['found']['seasonal_scaling']}"
            )
            return False, None, info

        # Validate required attributes
        required_attrs = ["pca", "varx_results"]
        missing_attrs = [
            attr for attr in required_attrs if not hasattr(noise_model, attr)
        ]
        if missing_attrs:
            info["message"] = f"Missing required attributes: {missing_attrs}"
            return False, None, info

        # A fit that dropped columns has lost warming or seasonal terms
        fit = noise_model.seasonal_model
        if getattr(fit, "rank_", None) is not None and fit.rank_ < fit.coef_.shape[1]:
            info["message"] = "Seasonal fit dropped terms (scikit-learn >= 1.9)"
            return False, None, info

        # Cache is valid
        info["message"] = (
            f"Cache valid: variable={variable_name}, "
            f"n_modes={n_modes}, lag_order={lag_order}"
        )
        return True, noise_model, info

    except Exception as e:  # pylint: disable=broad-exception-caught
        info["message"] = f"Error loading cache: {e}"
        return False, None, info


# def train_noise_model_from_composite(
#     data_getter,
#     experiments,
#     model_name,
#     variable_name,
#     n_modes=10,
#     lag_order=2,
#     cache_dir=None,
# ):
#     """
#     Train a noise model from composite experimental data.

#     Parameters
#     ----------
#     data_getter : Cmip6MeteorDataGetter
#         Data getter instance
#     experiments : list
#         List of experiments to use for training (e.g., ["historical", "ssp245"])
#     model_name : str
#         Name of the climate model
#     variable_name : str
#         Variable to model (e.g., 'tas', 'pr')
#     n_modes : int, default 10
#         Number of PCA modes
#     lag_order : int, default 2
#         VARX lag order
#     cache_dir : str, optional
#         Directory to cache the trained model

#     Returns
#     -------
#     MeteorNoiseGenerator
#         Fitted noise generator
#     """
#     # Use the new function for consistency
#     return train_noise_model_from_cmip6(
#         data_getter,
#         experiments,
#         model_name,
#         variable_name,
#         n_modes=n_modes,
#         lag_order=lag_order,
#         cache_dir=cache_dir,
#     )
