"""Feature extraction: raw / foundation inputs → feature store (C, H, E, labels)."""

__version__ = "0.1.0"

STAGES = (
    "labels",          # RNA → targets / E1
    "epigenome",       # bigwig prep (E0)
    "mixhic",          # MIX-HIC E embeddings (E2) + E3A dataset
    "chrombert",       # ChromBERT cohort + C embeddings
    "hicfoundation",   # Hi-C → H_row / H_center
    "mouse",           # mouse C/H + cohort lock + orthologs
    "assemble",        # write feature_store/{species}
)
