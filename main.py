from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    StandardScaler,
)

from config import (
    BASELINES,
    FEATURES,
    IMPUTER_MAX_ITER,
    INPUT_CSV,
    MIN_REGRESSION_ROWS,
    PERTURB_RUNS,
    PERTURB_SEED,
    PERTURB_SPREAD,
    PRICE_CATEGORY_ATTRIBUTES,
    PRICE_LINEAR_ATTRIBUTES,
    PRICE_LOG_ATTRIBUTES,
    PRICE_MODEL_ATTRIBUTES,
    PRICE_TERMS,
    SHORTLIST_CSV,
    Attribute,
    Column,
    FeatureConfig,
    Indicator,
    ValueKind,
)


class OutputColumn(StrEnum):
    TOTAL_SCORE = "Total Score"
    RANK = "Rank"
    RANK_MIN = "Rank Min"
    RANK_MAX = "Rank Max"
    PARETO = "Pareto"
    PARETO_PERCENT = "Pareto %"
    SCORE_GAP = "Score Gap"
    FAIR_PRICE = "Fair Price"
    PRICE_DIFF_PERCENT = "Price Diff %"


def build_feature_weights() -> np.ndarray:
    """Return feature weights in FEATURES order. Raise if any is non-positive or they don't sum to 1."""
    non_positive = [
        feature.attribute.column for feature in FEATURES if feature.weight <= 0
    ]
    if non_positive:
        raise ValueError(f"Feature weights must be positive: {non_positive}")

    weights = np.array([feature.weight for feature in FEATURES], dtype=float)
    total_weight = weights.sum()
    if not np.isclose(total_weight, 1.0):
        raise ValueError(f"Feature weights must sum to 1, got {total_weight:.4f}.")
    return weights


FEATURE_WEIGHTS = build_feature_weights()
REQUIRED_COLUMNS = frozenset({*Column, *(attribute.column for attribute in Attribute)})


def column_names(attributes: tuple[Attribute, ...]) -> list[str]:
    return [attribute.column for attribute in attributes]


# --- Parsing -----------------------------------------------------------------


def parse_numeric(series: pd.Series) -> pd.Series:
    """Convert a numeric column to float. Empty cells become NaN; any other non-number raises."""
    numeric_values = pd.to_numeric(series, errors="coerce")
    is_invalid = series.notna() & numeric_values.isna()
    if is_invalid.any():
        invalid_values = series[is_invalid].unique()
        examples = list(invalid_values[:5])
        raise ValueError(
            f"Column {series.name!r} has {int(is_invalid.sum())} non-numeric "
            f"value(s), e.g. {examples}"
        )
    return numeric_values.astype(float)


def parse_percent(series: pd.Series) -> pd.Series:
    """Convert a column of 'N%' strings to fractions. Empty cells become NaN; anything else raises."""
    text_values = series.astype("string").str.strip()
    has_percent_sign = text_values.str.endswith("%").fillna(False)
    is_invalid = series.notna() & ~has_percent_sign
    if is_invalid.any():
        invalid_values = series[is_invalid].unique()
        examples = list(invalid_values[:5])
        raise ValueError(
            f"Column {series.name!r} has {int(is_invalid.sum())} value(s) "
            f"without a '%' sign, e.g. {examples}"
        )

    number_text = text_values.str.removesuffix("%")
    percent_values = parse_numeric(number_text)
    return percent_values / 100.0


def normalize_text(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.strip().str.lower()
    is_empty = cleaned == ""
    return cleaned.mask(is_empty)


def map_category(categories: pd.Series, mapping: dict[str, float]) -> pd.Series:
    """Map normalized categories through `mapping`. NaN stays NaN; unknown values raise."""
    mapped_values = categories.map(mapping)
    is_unknown = categories.notna() & mapped_values.isna()
    if is_unknown.any():
        unknown_values = sorted(categories[is_unknown].unique())
        raise ValueError(
            f"Column {categories.name!r} has unmapped values: {unknown_values}"
        )
    return mapped_values.astype(float)


def parse_attribute(values: pd.Series, kind: ValueKind) -> pd.Series:
    match kind:
        case ValueKind.CATEGORY:
            return normalize_text(values)
        case ValueKind.NUMERIC:
            return parse_numeric(values)
        case ValueKind.PERCENT:
            return parse_percent(values)
        case _:
            assert_never(kind)


def parse_attributes(laptop_table: pd.DataFrame) -> pd.DataFrame:
    """Parse every attribute column once; one column per attribute, keyed by CSV name."""
    parsed_columns = {
        attribute.column: parse_attribute(
            laptop_table[attribute.column], attribute.kind
        )
        for attribute in Attribute
    }
    return pd.DataFrame(parsed_columns, index=laptop_table.index)


def parse_prices(laptop_table: pd.DataFrame) -> pd.Series:
    """Parse the Price column. Every listing must have a positive price."""
    prices = parse_numeric(laptop_table[Column.PRICE]).rename(Column.PRICE)
    is_invalid = ~prices.gt(0)
    if is_invalid.any():
        invalid_names = laptop_table.loc[is_invalid, Column.NAME].tolist()
        raise ValueError(f"Listings without a positive Price: {invalid_names}")
    return prices


# --- Imputation --------------------------------------------------------------


def impute_attributes(parsed_attributes: pd.DataFrame) -> pd.DataFrame:
    """Fill numeric gaps once, from every price-model attribute, for both scoring and the price model.

    Numbers are log-scaled (PRICE_LOG_ATTRIBUTES) and standardized, categories
    one-hot encoded; an iterative imputer fills the gaps, and the filled values
    are mapped back to their units and clipped to the observed range. Price is
    not an input, so imputing before the leave-one-out loop leaks no prices.
    """
    numeric_columns = [
        attribute.column
        for attribute in PRICE_MODEL_ATTRIBUTES
        if attribute.kind is not ValueKind.CATEGORY
    ]
    category_columns = [
        attribute.column
        for attribute in PRICE_MODEL_ATTRIBUTES
        if attribute.kind is ValueKind.CATEGORY
    ]
    observed = parsed_attributes[numeric_columns]
    empty_columns = observed.columns[observed.isna().all()].tolist()
    if empty_columns:
        raise ValueError(f"Attributes without any values: {empty_columns}")

    log_columns = column_names(PRICE_LOG_ATTRIBUTES)
    transformed = observed.copy()
    transformed[log_columns] = np.log1p(transformed[log_columns])
    means = transformed.mean()
    stds = transformed.std(ddof=0).replace(0.0, 1.0)
    standardized = (transformed - means) / stds
    one_hot = pd.get_dummies(parsed_attributes[category_columns], dtype=float)

    imputer = IterativeImputer(
        max_iter=IMPUTER_MAX_ITER,
        keep_empty_features=True,
        skip_complete=True,
    )
    filled = imputer.fit_transform(pd.concat([standardized, one_hot], axis=1))
    filled_numeric = pd.DataFrame(
        filled[:, : len(numeric_columns)],
        index=parsed_attributes.index,
        columns=numeric_columns,
    )
    filled_numeric = filled_numeric * stds + means
    filled_numeric[log_columns] = np.expm1(filled_numeric[log_columns])
    filled_numeric = filled_numeric.clip(observed.min(), observed.max(), axis=1)

    imputed_attributes = parsed_attributes.copy()
    imputed_attributes[numeric_columns] = observed.fillna(filled_numeric)
    return imputed_attributes


# --- Feature scoring ---------------------------------------------------------


def scale_min_max(values: pd.Series, *, invert: bool) -> pd.Series:
    """Scale to 0–1 over the observed range (1 = best). NaN stays NaN."""
    scaled = MinMaxScaler().fit_transform(values.to_frame())[:, 0]
    scores = pd.Series(scaled, index=values.index, name=values.name)
    return 1.0 - scores if invert else scores


def score_feature(values: pd.Series, feature: FeatureConfig) -> pd.Series:
    match feature.attribute.kind:
        case ValueKind.CATEGORY:
            return map_category(values, feature.mapping)
        case ValueKind.NUMERIC | ValueKind.PERCENT:
            return scale_min_max(values, invert=feature.invert)
        case _:
            assert_never(feature.attribute.kind)


def score_features(imputed_attributes: pd.DataFrame) -> pd.DataFrame:
    """One row per laptop, one column per feature, in FEATURES order. Raise if a score is still missing."""
    feature_scores = pd.DataFrame(
        {
            feature.attribute.column: score_feature(
                imputed_attributes[feature.attribute.column], feature
            )
            for feature in FEATURES
        },
        index=imputed_attributes.index,
    )
    missing_columns = feature_scores.columns[feature_scores.isna().any()].tolist()
    if missing_columns:
        raise ValueError(
            f"Scored columns with gaps that imputation does not fill: {missing_columns}"
        )
    return feature_scores


# --- Weights -----------------------------------------------------------------


def sample_weights() -> np.ndarray:
    """Return a (PERTURB_RUNS, features) array of randomly perturbed feature weights."""
    random_generator = np.random.default_rng(PERTURB_SEED)
    factors = random_generator.uniform(
        1.0 - PERTURB_SPREAD,
        1.0 + PERTURB_SPREAD,
        size=(PERTURB_RUNS, FEATURE_WEIGHTS.size),
    )
    return FEATURE_WEIGHTS * factors


def weighted_total(score_matrix: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    score_values = score_matrix.to_numpy(dtype=float)
    total_scores = score_values @ weights
    return pd.Series(
        total_scores, index=score_matrix.index, name=OutputColumn.TOTAL_SCORE
    )


# --- Frontier ----------------------------------------------------------------


def pareto_mask(prices: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Return is_pareto per listing; listings with identical (price, score) share the flag."""
    points = np.column_stack((prices, scores))
    unique_points, point_ids = np.unique(points, axis=0, return_inverse=True)
    unique_prices = unique_points[:, 0]
    unique_scores = unique_points[:, 1]

    order = np.lexsort((-unique_scores, unique_prices))  # price asc, score desc
    sorted_scores = unique_scores[order]
    best_so_far = np.maximum.accumulate(sorted_scores)
    best_before = np.concatenate(([-np.inf], best_so_far[:-1]))

    unique_is_pareto = np.empty(unique_scores.size, dtype=bool)
    unique_is_pareto[order] = sorted_scores > best_before
    return unique_is_pareto[point_ids.reshape(-1)]


def compute_frontier(prices: pd.Series, scores: pd.Series) -> pd.Series:
    price_values = prices.to_numpy(dtype=float)
    score_values = scores.to_numpy(dtype=float)
    is_pareto = pareto_mask(price_values, score_values)
    return pd.Series(is_pareto, index=prices.index, name=OutputColumn.PARETO)


def score_gap(prices: pd.Series, scores: pd.Series) -> pd.Series:
    """Best score at the same or lower price minus the laptop's own score (0 on the front)."""
    price_values = prices.to_numpy(dtype=float)
    score_values = scores.to_numpy(dtype=float)

    price_order = np.argsort(price_values, kind="stable")
    sorted_prices = price_values[price_order]
    best_score_so_far = np.maximum.accumulate(score_values[price_order])

    last_affordable = np.searchsorted(sorted_prices, price_values, side="right") - 1
    best_affordable_score = best_score_so_far[last_affordable]

    gap = best_affordable_score - score_values
    return pd.Series(gap, index=prices.index, name=OutputColumn.SCORE_GAP)


# --- Weight sensitivity ------------------------------------------------------


def weight_sensitivity(
    score_matrix: pd.DataFrame, prices: pd.Series, weights: np.ndarray
) -> pd.DataFrame:
    run_count = weights.shape[0]
    score_values = score_matrix.to_numpy(dtype=float)
    run_scores = score_values @ weights.T  # (laptops, runs)
    rank_matrix = rankdata(-run_scores, method="min", axis=0)

    price_values = prices.to_numpy(dtype=float)
    pareto_hits = np.zeros(len(score_matrix), dtype=int)
    for scores_in_run in run_scores.T:
        is_pareto = pareto_mask(price_values, scores_in_run)
        pareto_hits += is_pareto

    return pd.DataFrame(
        {
            OutputColumn.PARETO_PERCENT: pareto_hits / run_count * 100.0,
            OutputColumn.RANK_MIN: rank_matrix.min(axis=1).astype(int),
            OutputColumn.RANK_MAX: rank_matrix.max(axis=1).astype(int),
        },
        index=score_matrix.index,
    )


def format_rank(total_score: pd.Series, sensitivity: pd.DataFrame) -> pd.Series:
    """Rank laptops by total score and format as 'rank (best-worst)', e.g. '34 (30-36)'."""
    ranks = total_score.rank(ascending=False, method="min").astype(int)
    rank_label = (
        ranks.astype(str)
        + " ("
        + sensitivity[OutputColumn.RANK_MIN].astype(str)
        + "-"
        + sensitivity[OutputColumn.RANK_MAX].astype(str)
        + ")"
    )
    return rank_label.rename(OutputColumn.RANK)


# --- Fair price --------------------------------------------------------------


def price_input_column(factor: Attribute | Indicator) -> str:
    """Column name of a price-term factor after the preprocessor's encode and scale steps.

    The prefixes match the scaler's transformer names in build_preprocessor.
    """
    if isinstance(factor, Indicator):
        if factor.attribute not in PRICE_CATEGORY_ATTRIBUTES:
            raise ValueError(
                f"Indicator on {factor.attribute.column!r}: not a price-model category."
            )
        return f"remainder__{factor.attribute.column}_{factor.value}"
    if factor in PRICE_LOG_ATTRIBUTES:
        return f"log__{factor.column}"
    if factor in PRICE_LINEAR_ATTRIBUTES:
        return f"linear__{factor.column}"
    raise ValueError(
        f"Price-term factor {factor.column!r}: not a numeric price-model input."
    )


def validate_price_terms() -> None:
    """Raise if PRICE_TERMS has duplicate names or factors the price model doesn't have."""
    names = [term.name for term in PRICE_TERMS]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate price-term names: {duplicates}")
    for term in PRICE_TERMS:
        for factor in term.factors:
            price_input_column(factor)


validate_price_terms()


def factor_values(features: pd.DataFrame, factor: Attribute | Indicator) -> pd.Series:
    column = price_input_column(factor)
    if not isinstance(factor, Indicator):
        return features[column]
    # A category absent from the training rows gets no one-hot column: nobody has it.
    if column in features:
        is_value = features[column]
    else:
        is_value = pd.Series(0.0, index=features.index)
    return is_value if factor.present else 1.0 - is_value


def add_price_terms(features: pd.DataFrame) -> pd.DataFrame:
    """Append one column per PRICE_TERMS entry: the product of its factors."""
    term_columns = {}
    for term in PRICE_TERMS:
        product = factor_values(features, term.factors[0])
        for factor in term.factors[1:]:
            product = product * factor_values(features, factor)
        term_columns[term.name] = product
    return features.assign(**term_columns)


def build_preprocessor() -> Pipeline:
    """One-hot encode, log and/or scale numeric columns, then add PRICE_TERMS. Inputs arrive imputed."""
    log_columns = column_names(PRICE_LOG_ATTRIBUTES)
    linear_columns = column_names(PRICE_LINEAR_ATTRIBUTES)
    encoder = ColumnTransformer(
        [
            ("numeric", "passthrough", log_columns + linear_columns),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                column_names(PRICE_CATEGORY_ATTRIBUTES),
            ),
        ],
        verbose_feature_names_out=False,
    )
    log_and_scale = Pipeline(
        [
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    # One-hot columns pass through as 0/1.
    scaler = ColumnTransformer(
        [
            ("log", log_and_scale, log_columns),
            ("linear", StandardScaler(), linear_columns),
        ],
        remainder="passthrough",
    )
    return Pipeline(
        [
            ("encode", encoder),
            ("scale", scaler),
            ("terms", FunctionTransformer(add_price_terms)),
        ]
    ).set_output(transform="pandas")


@dataclass(frozen=True)
class PriceModelQuality:
    laptop_count: int
    median_abs_error_percent: float
    baseline_median_abs_error_percent: float
    log_r2_vs_baseline: float


def median_abs_percent_error(log_residuals: np.ndarray) -> float:
    """Median of |actual / predicted - 1|, in percent."""
    return float(np.median(np.abs(np.expm1(log_residuals))) * 100.0)


def measure_price_model_quality(
    log_prices: np.ndarray, predicted_log_prices: np.ndarray
) -> PriceModelQuality:
    """Compare LOO predictions with a LOO mean-log-price baseline."""
    laptop_count = log_prices.size
    baseline_log_prices = (log_prices.sum() - log_prices) / (laptop_count - 1)
    model_residuals = log_prices - predicted_log_prices
    baseline_residuals = log_prices - baseline_log_prices

    baseline_squared_error = np.sum(baseline_residuals**2)
    if baseline_squared_error == 0:
        raise ValueError("All prices are identical; model quality is undefined.")

    return PriceModelQuality(
        laptop_count=laptop_count,
        median_abs_error_percent=median_abs_percent_error(model_residuals),
        baseline_median_abs_error_percent=median_abs_percent_error(baseline_residuals),
        log_r2_vs_baseline=float(
            1.0 - np.sum(model_residuals**2) / baseline_squared_error
        ),
    )


def select_price_model_inputs(parsed_attributes: pd.DataFrame) -> pd.DataFrame:
    """Price-model columns; raise if any of them has no values for these laptops."""
    model_inputs = parsed_attributes.loc[:, column_names(PRICE_MODEL_ATTRIBUTES)]

    empty_columns = model_inputs.columns[model_inputs.isna().all()].tolist()
    if empty_columns:
        raise ValueError(f"Price inputs without any values: {empty_columns}")

    return model_inputs


def build_price_model() -> Pipeline:
    """Bayesian ridge on log price; regularization is estimated from the rows it is fitted on."""
    return Pipeline(
        [
            ("preprocess", build_preprocessor()),
            ("regressor", BayesianRidge()),
        ]
    )


def print_price_model_quality(
    quality: PriceModelQuality, model_name: str, ridge_alpha: float
) -> None:
    print(
        f"Fair-price model ({model_name}), leave-one-out over {quality.laptop_count} laptops:"
    )
    print(f"  median error:           {quality.median_abs_error_percent:.1f}%")
    print(f"  baseline median error:  {quality.baseline_median_abs_error_percent:.1f}%")
    print(f"  R² vs baseline (log):   {quality.log_r2_vs_baseline:.2f}")
    print(f"  equivalent Ridge alpha: {ridge_alpha:g}")
    print()


def estimate_fair_prices(
    parsed_attributes: pd.DataFrame, prices: pd.Series
) -> pd.DataFrame:
    """Leave-one-out fair price per laptop and how far its actual price is from it."""
    if len(prices) < MIN_REGRESSION_ROWS:
        raise ValueError(
            f"Fair-price model needs at least {MIN_REGRESSION_ROWS} laptops, "
            f"got {len(prices)}."
        )

    model_inputs = select_price_model_inputs(parsed_attributes)
    log_prices = np.log(prices.to_numpy(dtype=float))
    price_model = build_price_model()
    predicted_log_prices = np.asarray(
        cross_val_predict(price_model, model_inputs, log_prices, cv=LeaveOneOut()),
        dtype=float,
    )
    regressor = price_model.fit(model_inputs, log_prices).named_steps["regressor"]
    ridge_alpha = regressor.lambda_ / regressor.alpha_

    quality = measure_price_model_quality(log_prices, predicted_log_prices)
    print_price_model_quality(quality, type(regressor).__name__, ridge_alpha)

    return pd.DataFrame(
        {
            OutputColumn.FAIR_PRICE: np.exp(predicted_log_prices),
            OutputColumn.PRICE_DIFF_PERCENT: np.expm1(log_prices - predicted_log_prices)
            * 100.0,
        },
        index=prices.index,
    )


# --- Pipeline ----------------------------------------------------------------


def build_shortlist(
    report: pd.DataFrame, parsed_attributes: pd.DataFrame, laptop_table: pd.DataFrame
) -> pd.DataFrame:
    """Pareto front among laptops that meet every baseline, with URLs."""
    meets = pd.Series(True, index=report.index)
    for attribute, minimum in BASELINES.items():
        meets &= parsed_attributes.loc[report.index, attribute.column] >= minimum
    candidates = report[meets]
    on_front = pareto_mask(
        candidates[Column.PRICE].to_numpy(dtype=float),
        candidates[OutputColumn.TOTAL_SCORE].to_numpy(dtype=float),
    )
    shortlist = candidates[on_front]
    urls = laptop_table.loc[shortlist.index, Column.URL]
    return shortlist.assign(**{Column.URL: urls})


@dataclass(frozen=True)
class ActiveLaptops:
    """Parsed and scored laptops that have a URL, all sharing one index.

    parsed_attributes keeps the gaps; imputed_attributes has them filled.
    """

    names: pd.Series
    prices: pd.Series
    parsed_attributes: pd.DataFrame
    imputed_attributes: pd.DataFrame
    feature_scores: pd.DataFrame


def build_active_laptops(laptop_table: pd.DataFrame) -> ActiveLaptops:
    """Parse, impute and score every row (imputation and min–max ranges use all rows), then keep laptops with a URL."""
    parsed_attributes = parse_attributes(laptop_table)
    imputed_attributes = impute_attributes(parsed_attributes)
    feature_scores = score_features(imputed_attributes)
    has_url = normalize_text(laptop_table[Column.URL]).notna()
    active_table = laptop_table.loc[has_url]
    return ActiveLaptops(
        names=active_table[Column.NAME],
        prices=parse_prices(active_table),
        parsed_attributes=parsed_attributes.loc[has_url],
        imputed_attributes=imputed_attributes.loc[has_url],
        feature_scores=feature_scores.loc[has_url],
    )


def read_laptop_table() -> pd.DataFrame:
    """Read INPUT_CSV and check that every required column is present."""
    laptop_table = pd.read_csv(INPUT_CSV)
    missing_columns = sorted(REQUIRED_COLUMNS - set(laptop_table.columns))
    if missing_columns:
        missing_list = ", ".join(missing_columns)
        raise KeyError(f"Missing required CSV columns: {missing_list}")
    return laptop_table


def analyze_scores(laptops: ActiveLaptops) -> pd.DataFrame:
    """Total score, rank, Pareto front, score gap and weight sensitivity per laptop."""
    total_score = weighted_total(laptops.feature_scores, FEATURE_WEIGHTS)
    sensitivity = weight_sensitivity(
        laptops.feature_scores, laptops.prices, sample_weights()
    )
    return pd.concat(
        [
            total_score,
            format_rank(total_score, sensitivity),
            compute_frontier(laptops.prices, total_score),
            score_gap(laptops.prices, total_score),
            sensitivity[OutputColumn.PARETO_PERCENT],
        ],
        axis=1,
    )


def build_report(laptops: ActiveLaptops) -> pd.DataFrame:
    report = pd.concat(
        [
            laptops.names,
            laptops.prices,
            estimate_fair_prices(laptops.imputed_attributes, laptops.prices),
            analyze_scores(laptops),
        ],
        axis=1,
    )
    return report.sort_values(
        [OutputColumn.PARETO_PERCENT, OutputColumn.SCORE_GAP, Column.PRICE],
        ascending=[False, True, True],
    )


def main() -> None:
    laptop_table = read_laptop_table()
    laptops = build_active_laptops(laptop_table)
    report = build_report(laptops)
    shortlist = build_shortlist(report, laptops.parsed_attributes, laptop_table)
    print(shortlist.drop(columns=Column.URL).round(2).to_string(index=False))

    shortlist.round(2).to_csv(SHORTLIST_CSV, index=False)
    print(f"\nSaved {len(shortlist)} of {len(report)} laptops to {SHORTLIST_CSV.name}")


if __name__ == "__main__":
    main()
