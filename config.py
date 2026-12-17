from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, StrEnum, auto
from pathlib import Path

INPUT_CSV = Path(__file__).with_name("laptops.csv")
SHORTLIST_CSV = INPUT_CSV.with_name("shortlist.csv")

# --- Fair-price model --------------------------------------------------------

MIN_REGRESSION_ROWS = 10
IMPUTER_MAX_ITER = 50
PRICE_HUBER_ALPHA = 10.0
PRICE_HUBER_EPSILON = 1.2
PRICE_HUBER_MAX_ITER = 1000

# Accuracy check: grouped K-fold, repeated. Listings with the same brand, CPU score
# and GPU score form one group and are always held out together.
PRICE_CV_FOLDS = 10
PRICE_CV_REPEATS = 10
PRICE_CV_SEED = 0

# --- Weight sensitivity ------------------------------------------------------

PERTURB_RUNS = 1000
PERTURB_SPREAD = 0.20
PERTURB_SEED = 42

# --- Category mappings -------------------------------------------------------

CONDITION_SCORES = {"new": 1.0, "refurbished": 0.65, "used": 0.0}
SYSTEM_SCORES = {
    "chromeos": 0.0,
    "windows": 0.25,
    "macos": 0.625,
    "linux": 1.0,
    "noos": 1.0,
}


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
    FeatureConfig(Attribute.MULTI_CORE, weight=0.159),
    FeatureConfig(Attribute.RAM, weight=0.149),
    FeatureConfig(Attribute.GPU_OPENCL, weight=0.139),
    FeatureConfig(Attribute.TEMPERATURE, weight=0.139, invert=True),
    FeatureConfig(Attribute.BATTERY, weight=0.089),
    FeatureConfig(Attribute.CONDITION, weight=0.089, mapping=CONDITION_SCORES),
    FeatureConfig(Attribute.WEIGHT, weight=0.069, invert=True),
    FeatureConfig(Attribute.STORAGE, weight=0.049),
    FeatureConfig(Attribute.SYSTEM, weight=0.040, mapping=SYSTEM_SCORES),
    FeatureConfig(Attribute.PPI, weight=0.048),
    FeatureConfig(Attribute.BRAND_RELIABILITY, weight=0.030, invert=True),
)

# Minimum value per attribute; the shortlist is the Pareto front among laptops meeting all.
BASELINES: dict[Attribute, float] = {Attribute.RAM: 64}

PRICE_LOG_ATTRIBUTES: tuple[Attribute, ...] = (
    Attribute.MULTI_CORE,
    Attribute.GPU_OPENCL,
    Attribute.RAM,
    Attribute.BATTERY,
    Attribute.WEIGHT,
    Attribute.STORAGE,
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


# --- Fair-price model terms --------------------------------------------------


@dataclass(frozen=True)
class Indicator:
    """1 for laptops whose category `attribute` equals `value`, else 0.

    `value` is the lowercase, trimmed form used after parsing. With
    `present=False` the indicator is flipped: 0 for `value`, 1 otherwise.
    """

    attribute: Attribute
    value: str
    present: bool = True

    def __post_init__(self) -> None:
        if self.attribute.kind is not ValueKind.CATEGORY:
            raise ValueError(
                f"Indicator on {self.attribute.column!r}: needs a CATEGORY attribute."
            )
        if self.value != self.value.strip().lower():
            raise ValueError(
                f"Indicator value {self.value!r}: use the lowercase, trimmed form."
            )


@dataclass(frozen=True)
class PriceTerm:
    """Extra price-model input: the product of its factors.

    Numeric factors are the scaled price-model inputs (log or linear), so the
    same attribute twice gives a curve and two attributes an interaction.
    """

    name: str
    factors: tuple[Attribute | Indicator, ...]

    def __post_init__(self) -> None:
        if not self.factors:
            raise ValueError(f"Price term {self.name!r}: needs at least one factor.")


APPLE = Indicator(Attribute.BRAND, "apple")
NOT_APPLE_GPU = Indicator(Attribute.GPU_VENDOR, "apple", present=False)
USED = Indicator(Attribute.CONDITION, "used")

PRICE_TERMS: tuple[PriceTerm, ...] = (
    # Apple: own RAM and storage slopes; Intel Macs priced apart.
    PriceTerm("apple_ram", (APPLE, Attribute.RAM)),
    PriceTerm("apple_storage", (APPLE, Attribute.STORAGE)),
    PriceTerm("is_intel_mac", (APPLE, NOT_APPLE_GPU)),
    # Used laptops lose value with age at their own rate.
    PriceTerm("used_year", (USED, Attribute.YEAR)),
    # Curves and interactions.
    PriceTerm("multi_core_sq", (Attribute.MULTI_CORE, Attribute.MULTI_CORE)),
    PriceTerm("gpu_sq", (Attribute.GPU_OPENCL, Attribute.GPU_OPENCL)),
    PriceTerm("cpu_gpu", (Attribute.MULTI_CORE, Attribute.GPU_OPENCL)),
    PriceTerm("apple_cpu", (APPLE, Attribute.MULTI_CORE)),
    PriceTerm("year_sq", (Attribute.YEAR, Attribute.YEAR)),
    PriceTerm("cpu_year", (Attribute.MULTI_CORE, Attribute.YEAR)),
    PriceTerm("ram_cpu", (Attribute.RAM, Attribute.MULTI_CORE)),
    PriceTerm("ram_gpu", (Attribute.RAM, Attribute.GPU_OPENCL)),
    PriceTerm("weight_sq", (Attribute.WEIGHT, Attribute.WEIGHT)),
)
