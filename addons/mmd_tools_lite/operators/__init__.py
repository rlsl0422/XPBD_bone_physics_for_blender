"""Operators package for MMD Tools Lite."""

from . import import_ops, pipeline_ops

CLASSES = (
    *import_ops.CLASSES,
    *pipeline_ops.CLASSES,
)
