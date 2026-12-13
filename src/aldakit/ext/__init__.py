"""Vendored external packages.

``prompt_toolkit`` 3.0.52 (BSD-3-Clause) and ``wcwidth`` 0.2.14 (MIT), each
with its LICENSE. Their absolute imports were rewritten to ``aldakit.ext.*``
so the copies do not need ``sys.path`` and do not shadow installed ones::

    sed -E 's/^( *)from (prompt_toolkit|wcwidth)([. ])/\1from aldakit.ext.\2\3/'

Repeat that rewrite when updating either package.
"""
