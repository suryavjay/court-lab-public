"""Offline basketball models and evaluation tools for Court Lab.

Inputs use string team and player IDs. The regular-season filter reads the
first three characters of game IDs, so synthetic games start with "002-demo-".
The package reads no data on import. Callers supply their tables, equations,
or paths to local forecast and quote files.
"""
