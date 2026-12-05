"""Textual chat shell for the staged coding agent.

Nothing in this package is imported by the pipeline. The agent engine only knows about
``helpers.events.ProgressEvent``; this package subscribes to those events.
"""
