#!/usr/bin/env python3
"""Compatibility entry for callers using the original skills/scripts path."""
if __package__:
    from ._loop_compat import delegate
else:
    from _loop_compat import delegate

delegate(__name__, __file__)
