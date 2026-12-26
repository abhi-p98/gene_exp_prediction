"""timm 0.3.2 (pinned for HiCFoundation; imported by the MIX-HIC map branch) imports torch._six, which newer torch
removed. Same shim as k562_crispr/common.py: provide the three names timm uses."""
import collections.abc
import sys
import types

if "torch._six" not in sys.modules:
    six = types.ModuleType("torch._six")
    six.container_abcs = collections.abc
    six.string_classes = (str, bytes)
    six.int_classes = int
    sys.modules["torch._six"] = six
