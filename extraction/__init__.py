"""Feature extraction: raw / foundation inputs → feature store (C, H, E, labels)."""

__version__ = "0.1.0"

STAGES = (
    "labels",          # RNA → targets / E1
    "epigenome",       # bigwig prep (E0)
    "chrombert",       # ChromBERT cohort + base region embeddings
    "hicfoundation",   # Hi-C → H_row / H_center
    "mouse",           # mouse C/H + cohort lock + orthologs
    "assemble",        # write feature_store/{species} (meta, H, base C, placeholder E)
    "es_pretrain",     # fold-safe E-S multimodal pretrain → es_checkpoints/*/best.pt
    "mixhic",          # extract es_E overlays from trained encoders
    "access",          # BW features → fit AccessAdapter → access_C overlays
)
