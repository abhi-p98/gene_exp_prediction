"""Gene expression prediction with three finalized gating architectures."""

__version__ = "1.0.0"

ARCH_NAME = {
    "GES_SCALAR_C_E": "LatentGate-Scalar (C ← E)",
    "SG_HE_C": "OutputGate (H+E ← C)",
    "SG_CE_H": "OutputGate (C+E ← H)",
}
MODELS = tuple(ARCH_NAME.keys())
