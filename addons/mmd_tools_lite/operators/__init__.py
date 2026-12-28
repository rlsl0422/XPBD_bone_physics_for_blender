"""Operators package for MMD Tools Lite."""

from . import finger_ops, import_ops, pipeline_ops

CLASSES = (
    *import_ops.CLASSES,
    *pipeline_ops.CLASSES,
    *finger_ops.CLASSES,
)
