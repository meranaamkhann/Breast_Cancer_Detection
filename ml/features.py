"""Single source of truth for feature names, order and descriptions (WDBC)."""

TARGET = "malignant"  # 1 = malignant (M), 0 = benign (B)

BASE_FEATURES = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
]
STATS = ["mean", "se", "worst"]  # order used in the UCI wdbc.data file

# Column order identical to the UCI file: 10 means, 10 standard errors, 10 worst values.
FEATURES = [f"{b}_{s}" for s in STATS for b in BASE_FEATURES]

DESCRIPTIONS = {
    "radius": "Mean distance from the nucleus centre to points on its perimeter",
    "texture": "Standard deviation of grey-scale values within the nucleus",
    "perimeter": "Length of the nucleus boundary",
    "area": "Area of the nucleus",
    "smoothness": "Local variation in radius lengths",
    "compactness": "perimeter^2 / area - 1.0",
    "concavity": "Severity of concave portions of the contour",
    "concave_points": "Number of concave portions of the contour",
    "symmetry": "Symmetry of the nucleus",
    "fractal_dimension": "'Coastline approximation' - 1",
}
STAT_DESCRIPTIONS = {
    "mean": "Mean over all nuclei in the image",
    "se": "Standard error over all nuclei in the image",
    "worst": "Mean of the three largest values over all nuclei in the image",
}

DISCLAIMER = (
    "This application is an educational and research prototype. It has not been validated "
    "for clinical use and must not be used to diagnose, rule out, or make treatment decisions "
    "about breast cancer. Results require interpretation by qualified healthcare professionals."
)
