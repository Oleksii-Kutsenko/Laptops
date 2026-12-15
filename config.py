from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, StrEnum, auto
from pathlib import Path

INPUT_CSV = Path(__file__).with_name("laptops.csv")
SHORTLIST_CSV = INPUT_CSV.with_name("shortlist.csv")

# --- Scoring -----------------------------------------------------------------

SCORE_IMPUTER_NEIGHBORS = 5

# --- Fair-price model --------------------------------------------------------


MIN_REGRESSION_ROWS = 10
IMPUTER_MAX_ITER = 50


class PriceRegressor(StrEnum):
    BAYESIAN_RIDGE = auto()
    HUBER = auto()
    PLS = auto()
    KNN = auto()


PRICE_BLEND_WEIGHTS: dict[PriceRegressor, float] = {
    PriceRegressor.BAYESIAN_RIDGE: 1.0,
    PriceRegressor.HUBER: 0.0,
    PriceRegressor.PLS: 0.0,
    PriceRegressor.KNN: 0.0,
}
HUBER_MAX_ITER = 1000
PLS_COMPONENTS = 3
KNN_NEIGHBORS = 5


# --- Weight sensitivity ------------------------------------------------------

PERTURB_RUNS = 1000
PERTURB_SPREAD = 0.20
PERTURB_SEED = 42

# --- Category mappings -------------------------------------------------------

CONDITION_SCORES = {"new": 1.0, "refurbished": 0.65, "used": 0.0}
SYSTEM_SCORES = {"windows": 0.0, "macos": 0.5, "linux": 1.0, "noos": 1.0}


# --- Features and weights ----------------------------------------------------


class ValueKind(Enum):
    NUMERIC = auto()
    PERCENT = auto()
    CATEGORY = auto()


class Column(StrEnum):
    """Listing columns that are neither scored nor used by the price model."""

    NAME = "Laptop Name"
    PRICE = "Price"
    URL = "URL"


class Attribute(Enum):
    """Laptop attribute columns in the CSV, each with the way it is parsed."""

    CPU_VENDOR = ("CPU Vendor", ValueKind.CATEGORY)
    MULTI_CORE = ("Geekbench 7.0 Multi-Core", ValueKind.NUMERIC)
    GPU_VENDOR = ("GPU Vendor", ValueKind.CATEGORY)
    GPU_OPENCL = ("Geekbench 6.7.1 GPU OpenCL", ValueKind.NUMERIC)
    RAM = ("RAM", ValueKind.NUMERIC)
    BATTERY = ("Battery", ValueKind.NUMERIC)
    CONDITION = ("New", ValueKind.CATEGORY)
    WEIGHT = ("Weight", ValueKind.NUMERIC)
    STORAGE = ("Storage", ValueKind.NUMERIC)
    SYSTEM = ("System", ValueKind.CATEGORY)
    PPI = ("PPI", ValueKind.NUMERIC)
    SCREEN_SIZE = ("Screen Size", ValueKind.NUMERIC)
    TEMPERATURE = ("Temperature", ValueKind.NUMERIC)
    BRAND_RELIABILITY = ("Brand Reliability", ValueKind.PERCENT)
    BRAND = ("Brand", ValueKind.CATEGORY)
    YEAR = ("Year", ValueKind.NUMERIC)

    def __init__(self, column: str, kind: ValueKind) -> None:
        self.column = column
        self.kind = kind


@dataclass(frozen=True)
class FeatureConfig:
    attribute: Attribute
    weight: float
    invert: bool = False
    mapping: dict[str, float] | None = None

    def __post_init__(self) -> None:
        is_category = self.attribute.kind is ValueKind.CATEGORY
        has_mapping = self.mapping is not None
        if is_category != has_mapping:
            raise ValueError(
                f"Feature {self.attribute.column!r}: a mapping is required for "
                "CATEGORY and not allowed for other kinds."
            )
        if is_category and self.invert:
            raise ValueError(
                f"Feature {self.attribute.column!r}: invert has no effect on "
                "CATEGORY; encode the order in the mapping."
            )


FEATURES: tuple[FeatureConfig, ...] = (
    FeatureConfig(Attribute.MULTI_CORE, weight=0.16),
    FeatureConfig(Attribute.RAM, weight=0.16),
    FeatureConfig(Attribute.GPU_OPENCL, weight=0.15),
    FeatureConfig(Attribute.TEMPERATURE, weight=0.14, invert=True),
    FeatureConfig(Attribute.BATTERY, weight=0.09),
    FeatureConfig(Attribute.CONDITION, weight=0.09, mapping=CONDITION_SCORES),
    FeatureConfig(Attribute.WEIGHT, weight=0.05, invert=True),
    FeatureConfig(Attribute.STORAGE, weight=0.05),
    FeatureConfig(Attribute.SYSTEM, weight=0.04, mapping=SYSTEM_SCORES),
    FeatureConfig(Attribute.PPI, weight=0.04),
    FeatureConfig(Attribute.BRAND_RELIABILITY, weight=0.03, invert=True),
)

PRICE_LOG_ATTRIBUTES: tuple[Attribute, ...] = (
    Attribute.MULTI_CORE,
    Attribute.GPU_OPENCL,
    Attribute.RAM,
    Attribute.BATTERY,
    Attribute.WEIGHT,
    Attribute.STORAGE,
    Attribute.BRAND_RELIABILITY,
)
PRICE_LINEAR_ATTRIBUTES: tuple[Attribute, ...] = (
    Attribute.YEAR,
    Attribute.SCREEN_SIZE,
    Attribute.TEMPERATURE,
    Attribute.PPI,
)
PRICE_CATEGORY_ATTRIBUTES: tuple[Attribute, ...] = (
    Attribute.CONDITION,
    Attribute.SYSTEM,
    Attribute.BRAND,
    # Attribute.CPU_VENDOR, # not improving error
    Attribute.GPU_VENDOR,
)
PRICE_MODEL_ATTRIBUTES: tuple[Attribute, ...] = (
    *PRICE_LOG_ATTRIBUTES,
    *PRICE_LINEAR_ATTRIBUTES,
    *PRICE_CATEGORY_ATTRIBUTES,
)
