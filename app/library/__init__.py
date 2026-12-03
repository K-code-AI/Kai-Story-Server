"""The model library: a central catalogue of what is actually on disk.

Two modules, deliberately split. `formats.py` reads a file and says what it is
— no database, no roots, nothing to configure. `catalogue.py` owns the rows:
one entry per distinct piece of content, plus every place it happens to live.
"""
